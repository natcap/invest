# coding=UTF-8
"""Carbon Storage and Sequestration."""
import csv
import logging
import os

from osgeo import gdal
from osgeo import osr
import numpy
import pygeoprocessing

from natcap.invest import validation
from natcap.invest import utils
from natcap.invest import spec
from natcap.invest.unit_registry import u
from natcap.invest import gettext
from natcap.invest import keywords

LOGGER = logging.getLogger(__name__)

_model_description = gettext(
    """
    The InVEST Carbon Storage and Sequestration model uses maps of land use
    along with stocks in four carbon pools (aboveground biomass,
    belowground biomass, soil, and dead organic matter) to estimate the
    amount of carbon stored in a landscape at baseline or the amount of
    carbon sequestered over time. Optionally, the market or social value of
    sequestered carbon, its annual rate of change, and a discount rate can
    be used to estimate the value of this ecosystem service to society.
    """)

MODEL_SPEC = spec.ModelSpec(
    model_id="carbon",
    model_title=gettext("Carbon Storage and Sequestration"),
    userguide="carbonstorage.html",
    reporter="natcap.invest.carbon.reporter",
    about=_model_description,
    validate_spatial_overlap=True,
    different_projections_ok=True,
    default_projection_id="lulc_bas_path",
    default_pixelsize_id="lulc_bas_path",
    aliases=(),
    module_name=__name__,
    input_field_order=[
        ["workspace_dir", "results_suffix"],
        ["aoi_path", "lulc_bas_path", "carbon_pools_path"],
        ["calc_sequestration", "lulc_alt_path"],
        ["do_valuation", "lulc_bas_year", "lulc_alt_year", "price_per_metric_ton_of_c",
         "discount_rate", "rate_change"],
        ["target_projection_id", "target_pixelsize_id"]
    ],
    aoi_input_id="aoi_path",
    inputs=[
        spec.WORKSPACE,
        spec.SUFFIX,
        spec.N_WORKERS,
        spec.AOI.model_copy(update=dict(
            about=gettext(
                "If included, the AOI will be used at the beginning of the model run"
                " to clip the input raster(s) and mask out pixels that don't overlap"
                " the AOI's polygons."
            ),
            required=False)),
        spec.SingleBandRasterInput(
            id="lulc_bas_path",
            name=gettext("baseline LULC"),
            about=gettext(
                "A map of LULC for the baseline scenario, which must occur prior to the"
                " alternate scenario. All values in this raster must have corresponding"
                " entries in the Carbon Pools table."
            ),
            keywords=[keywords.LULC],
            data_type=int,
            units=None,
        ),
        spec.BooleanInput(
            id="calc_sequestration",
            name=gettext("calculate sequestration"),
            about=gettext(
                "Run sequestration analysis. This requires inputs of LULC maps for both"
                " baseline and alternate scenarios. Required if run valuation model is"
                " selected."
            ),
            required="do_valuation"
        ),
        spec.SingleBandRasterInput(
            id="lulc_alt_path",
            name=gettext("alternate LULC"),
            about=gettext(
                "A map of LULC for the alternate scenario, which must occur after the"
                " baseline scenario. All values in this raster must have corresponding"
                " entries in the Carbon Pools table. This raster must align with the"
                " Baseline LULC raster. Required if Calculate Sequestration is selected."
            ),
            keywords=[keywords.LULC],
            required="calc_sequestration",
            allowed="calc_sequestration",
            data_type=int,
            units=None,
        ),
        spec.CSVInput(
            id="carbon_pools_path",
            name=gettext("carbon pools"),
            about=gettext(
                "A table that maps each LULC code to carbon pool data for that LULC type."
            ),
            keywords=[keywords.CARBON],
            columns=[
                spec.LULC_TABLE_COLUMN,
                spec.NumberInput(
                    id="c_above",
                    about=gettext("Carbon density of aboveground biomass."),
                    keywords=[keywords.ABOVEGROUND_BIOMASS_CARBON],
                    units=u.metric_ton / u.hectare
                ),
                spec.NumberInput(
                    id="c_below",
                    about=gettext("Carbon density of belowground biomass."),
                    keywords=[keywords.BELOWGROUND_BIOMASS_CARBON],
                    units=u.metric_ton / u.hectare
                ),
                spec.NumberInput(
                    id="c_soil",
                    about=gettext("Carbon density of soil."),
                    keywords=[keywords.SOIL_ORGANIC_CARBON],
                    units=u.metric_ton / u.hectare
                ),
                spec.NumberInput(
                    id="c_dead",
                    about=gettext("Carbon density of dead matter."),
                    keywords=[keywords.DEAD_BIOMASS_CARBON],
                    units=u.metric_ton / u.hectare
                )
            ],
            index_col="lucode"
        ),
        spec.NumberInput(
            id="lulc_bas_year",
            name=gettext("baseline LULC year"),
            about=gettext(
                "The calendar year of the baseline scenario depicted in the baseline LULC"
                " map. Must be < alternate LULC year. Required if Run Valuation model is"
                " selected."
            ),
            required="do_valuation",
            allowed="do_valuation",
            units=u.year_AD,
            expression="float(value).is_integer()"
        ),
        spec.NumberInput(
            id="lulc_alt_year",
            name=gettext("alternate LULC year"),
            about=gettext(
                "The calendar year of the alternate scenario depicted in the alternate"
                " LULC map. Must be > baseline LULC year. Required if Run Valuation model"
                " is selected."
            ),
            required="do_valuation",
            allowed="do_valuation",
            units=u.year_AD,
            expression="float(value).is_integer()"
        ),
        spec.BooleanInput(
            id="do_valuation",
            name=gettext("run valuation model"),
            about=gettext(
                "Calculate net present value for the alternate scenario and report it in"
                " the final HTML document."
            ),
            required=False,
            allowed="calc_sequestration"
        ),
        spec.NumberInput(
            id="price_per_metric_ton_of_c",
            name=gettext("price of carbon"),
            about=gettext(
                "The present value of carbon. Required if Run Valuation model is"
                " selected."
            ),
            required="do_valuation",
            allowed="do_valuation",
            units=u.currency / u.metric_ton
        ),
        spec.PercentInput(
            id="discount_rate",
            name=gettext("annual market discount rate"),
            about=gettext(
                "The annual market discount rate in the price of carbon, which reflects"
                " society's preference for immediate benefits over future benefits."
                " Required if Run Valuation model is selected. This assumes that the"
                " baseline scenario is current and the alternate scenario is in the"
                " future."
            ),
            required="do_valuation",
            allowed="do_valuation",
        ),
        spec.PercentInput(
            id="rate_change",
            name=gettext("annual price change"),
            about=gettext(
                "The relative annual change of the price of carbon. Required if Run"
                " Valuation model is selected."
            ),
            required="do_valuation",
            allowed="do_valuation",
        ),
        spec.TARGET_PROJECTION.model_copy(update=dict(
            projection_units=u.meter
        )),
        spec.TARGET_PIXELSIZE
    ],
    outputs=[
        spec.SingleBandRasterOutput(
            id="c_storage_bas",
            path="c_storage_bas.tif",
            about=gettext(
                "Raster showing the amount of carbon stored in each pixel for the"
                " baseline scenario. It is a sum of all of the carbon pools provided by"
                " the biophysical table."
            ),
            data_type=float,
            units=u.metric_ton / u.hectare
        ),
        spec.SingleBandRasterOutput(
            id="c_storage_alt",
            path="c_storage_alt.tif",
            about=gettext(
                "Raster showing the amount of carbon stored in each pixel for the"
                " alternate scenario. It is a sum of all of the carbon pools provided by"
                " the biophysical table."
            ),
            created_if="lulc_alt_path",
            data_type=float,
            units=u.metric_ton / u.hectare
        ),
        spec.SingleBandRasterOutput(
            id="c_change_bas_alt",
            path="c_change_bas_alt.tif",
            about=gettext(
                "Raster showing the difference in carbon stored between the alternate"
                " landscape and the baseline landscape. In this map some values may be"
                " negative and some positive. Positive values indicate sequestered"
                " carbon, negative values indicate carbon that was lost."
            ),
            created_if="lulc_alt_path",
            data_type=float,
            units=u.metric_ton / u.hectare
        ),
        spec.SingleBandRasterOutput(
            id="npv_alt",
            path="npv_alt.tif",
            about=gettext(
                "Raster showing the economic value of carbon sequestered between the"
                " baseline and the alternate landscape dates."
            ),
            created_if="lulc_alt_path",
            data_type=float,
            units=u.currency / u.hectare
        ),
        spec.CSVOutput(
            id="summary_csv",
            path="raster_values_summary.csv",
            about=gettext(
                "Table summarizing output raster total values, units, and filenames."
            ),
            columns=[
                spec.StringOutput(
                    id="raster_label",
                    about=gettext("Label for the raster being described"),
                ),
                spec.NumberOutput(
                    id="total",
                    about=gettext(
                        "Sum of raster values (units depend upon the raster"
                        " being summed and are listed in the 'units' column)"),
                    units=u.other
                ),
                spec.StringOutput(
                    id="units",
                    about=gettext("The units of the value in the 'total' column"),
                ),
                spec.StringOutput(
                    id="filename",
                    about=gettext("The raster filename"),
                ),
            ],
            index_col="raster_label"
        ),
        spec.VectorOutput(
            id="reprojected_aoi",
            path="intermediate_outputs/reprojected_aoi.gpkg",
            about=gettext(
                "Reprojected copy of the AOI vector. Created if the input AOI vector"
                " is in a different projection than the Target Projection."
            ),
            geometry_types={"POLYGON", "MULTIPOLYGON"},
            fields=[]
        ),
        spec.SingleBandRasterOutput(
            id="aligned_lulc_bas",
            path="intermediate_outputs/aligned_lulc_bas.tif",
            about=gettext(
                "Copy of the baseline LULC input, aligned, clipped, and reprojected"
                " to match the other spatial inputs. If no other spatial inputs are"
                " included, this will be a copy of the input baseline LULC."
            ),
            data_type=int,
            units=None
        ),
        spec.SingleBandRasterOutput(
            id="aligned_lulc_alt",
            path="intermediate_outputs/aligned_lulc_alt.tif",
            about=gettext(
                "Copy of the alternate LULC input, aligned, clipped, and reprojected"
                " to match the other spatial inputs."
            ),
            data_type=int,
            units=None
        ),
        spec.SingleBandRasterOutput(
            id="c_above_bas",
            path="intermediate_outputs/c_above_bas.tif",
            about=gettext(
                "Raster of aboveground carbon values in the baseline scenario,"
                " mapped from the Carbon Pools table to the LULC."
            ),
            data_type=float,
            units=u.metric_ton / u.hectare
        ),
        spec.SingleBandRasterOutput(
            id="c_above_alt",
            path="intermediate_outputs/c_above_alt.tif",
            about=gettext(
                "Raster of aboveground carbon values in the alternate scenario,"
                " mapped from the Carbon Pools table to the LULC."
            ),
            data_type=float,
            units=u.metric_ton / u.hectare
        ),
        spec.SingleBandRasterOutput(
            id="c_below_bas",
            path="intermediate_outputs/c_below_bas.tif",
            about=gettext(
                "Raster of belowground carbon values in the baseline scenario,"
                " mapped from the Carbon Pools table to the LULC."
            ),
            data_type=float,
            units=u.metric_ton / u.hectare
        ),
        spec.SingleBandRasterOutput(
            id="c_below_alt",
            path="intermediate_outputs/c_below_alt.tif",
            about=gettext(
                "Raster of belowground carbon values in the alternate scenario,"
                " mapped from the Carbon Pools table to the LULC."
            ),
            data_type=float,
            units=u.metric_ton / u.hectare
        ),
        spec.SingleBandRasterOutput(
            id="c_soil_bas",
            path="intermediate_outputs/c_soil_bas.tif",
            about=gettext(
                "Raster of soil carbon values in the baseline scenario, mapped"
                " from the Carbon Pools table to the LULC."
            ),
            data_type=float,
            units=u.metric_ton / u.hectare
        ),
        spec.SingleBandRasterOutput(
            id="c_soil_alt",
            path="intermediate_outputs/c_soil_alt.tif",
            about=gettext(
                "Raster of soil carbon values in the alternate scenario, mapped"
                " from the Carbon Pools table to the LULC."
            ),
            data_type=float,
            units=u.metric_ton / u.hectare
        ),
        spec.SingleBandRasterOutput(
            id="c_dead_bas",
            path="intermediate_outputs/c_dead_bas.tif",
            about=gettext(
                "Raster of dead matter carbon values in the baseline scenario,"
                " mapped from the Carbon Pools table to the LULC."
            ),
            data_type=float,
            units=u.metric_ton / u.hectare
        ),
        spec.SingleBandRasterOutput(
            id="c_dead_alt",
            path="intermediate_outputs/c_dead_alt.tif",
            about=gettext(
                "Raster of dead matter carbon values in the alternate scenario,"
                " mapped from the Carbon Pools table to the LULC."
            ),
            data_type=float,
            units=u.metric_ton / u.hectare
        ),
        spec.TASKGRAPH_CACHE
    ]
)

# -1.0 since carbon stocks are 0 or greater
_CARBON_NODATA = -1.0


def execute(args):
    """Carbon.

    Calculate the amount of carbon stocks given a landscape, or the difference
    due to some change, and calculate economic valuation on those scenarios.

    The model can operate on a single scenario or a combined baseline and
    alternate scenario.

    Args:
        args['workspace_dir'] (string): a path to the directory that will
            write output and other temporary files during calculation.
        args['results_suffix'] (string): appended to any output file name.
        args['aoi_path'] (string): path to a vector that indicates the area
            over which the model should run.
        args['lulc_bas_path'] (string): a path to a raster representing the
            baseline carbon stocks.
        args['calc_sequestration'] (bool): if true, sequestration should
            be calculated and 'lulc_alt_path' should be defined.
        args['lulc_alt_path'] (string): a path to a raster representing alternate
            landcover scenario.  Optional, but if present and well defined
            will trigger a sequestration calculation.
        args['carbon_pools_path'] (string): path to CSV or that indexes carbon
            storage density to lulc codes. (required if 'do_uncertainty' is
            false)
        args['lulc_bas_year'] (int/string): an integer representing the year
            of `args['lulc_bas_path']` used if `args['do_valuation']`
            is True.
        args['lulc_alt_year'](int/string): an integer representing the year
            of `args['lulc_alt_path']` used in valuation if it exists.
            Required if  `args['do_valuation']` is True and
            `args['lulc_alt_path']` is present and well defined.
        args['do_valuation'] (bool): if true then run the valuation model on
            available outputs. Calculate NPV for an alternate scenario and
            report in final HTML document.
        args['price_per_metric_ton_of_c'] (float): Is the present value of
            carbon per metric ton. Used if `args['do_valuation']` is present
            and True.
        args['discount_rate'] (float): Discount rate used if NPV calculations
            are required.  Used if `args['do_valuation']` is  present and
            True.
        args['rate_change'] (float): Annual rate of change in price of carbon
            as a percentage.  Used if `args['do_valuation']` is  present and
            True.
        args['target_projection_id'] (string): (optional) ``id`` of a spatial
            input listed in ``MODEL_SPEC.inputs`` that defines the target
            projection.
        args['target_pixelsize_id'] (string): (optional) ``id`` of a spatial
            input listed in ``MODEL_SPEC.inputs`` that defines the target
            pixel size.
        args['n_workers'] (int): (optional) The number of worker processes to
            use for processing this model.  If omitted, computation will take
            place in the current process.

    Returns:
        File registry dictionary mapping MODEL_SPEC output ids to absolute paths
    """
    args, file_registry, graph = MODEL_SPEC.setup(args)
    args = MODEL_SPEC.preprocess_spatial_reference_args(args)
    target_projection_path = args[args['target_projection_id']]
    target_pixelsize_path = args[args['target_pixelsize_id']]

    if (args['do_valuation'] and
            args['lulc_bas_year'] >= args['lulc_alt_year']):
        raise ValueError(
            "Invalid input for lulc_bas_year or lulc_alt_year. The Alternate "
            f"LULC Year ({args['lulc_alt_year']}) must be greater "
            f"than the Baseline LULC Year ({args['lulc_bas_year']}). "
            "Ensure that the Baseline LULC Year is earlier than the Alternate LULC Year."
        )

    valid_scenarios = []
    lulc_raster_path_list = []
    aligned_lulc_raster_path_list = []

    for scenario_type in ['bas', 'alt']:
        lulc_key = f"lulc_{scenario_type}_path"
        if args[lulc_key]:
            lulc_raster_path_list.append(args[lulc_key])
            aligned_lulc_raster_path_list.append(
                    file_registry[f'aligned_lulc_{scenario_type}'])
            valid_scenarios.append(scenario_type)

    target_projection_wkt = utils.get_raster_or_vector_projection(
            target_projection_path)
    target_pixelsize = utils.get_raster_pixel_size_in_target_proj_units(
            target_pixelsize_path, target_projection_wkt, args.get(['aoi_path']))

    align_dependent_tasks = []
    aoi_path = args.get('aoi_path')
    if aoi_path:
        aoi_projection_wkt = utils.get_raster_or_vector_projection(
            args['aoi_path'])
        aoi_sr = osr.SpatialReference()
        aoi_sr.ImportFromWkt(aoi_projection_wkt)

        target_sr = osr.SpatialReference()
        target_sr.ImportFromWkt(target_projection_wkt)

        if not aoi_sr.IsSame(target_sr):
            reproject_aoi = graph.add_task(
                func=pygeoprocessing.reproject_vector,
                args=(
                    args['aoi_path'], target_projection_wkt,
                    file_registry['reprojected_aoi']),
                kwargs={'driver_name': 'GPKG'},
                target_path_list=[file_registry['reprojected_aoi']],
                task_name='reproject aoi')
            aoi_path = file_registry['reprojected_aoi']
            align_dependent_tasks = [reproject_aoi]

    mask_options = {'mask_vector_path': aoi_path} if aoi_path else None
    base_vector_path_list = [aoi_path] if aoi_path else None

    align_task = graph.add_task(
        func=pygeoprocessing.align_and_resize_raster_stack,
        kwargs={
            'base_raster_path_list': lulc_raster_path_list,
            'target_raster_path_list': aligned_lulc_raster_path_list,
            'resample_method_list': ['near']*len(lulc_raster_path_list),
            'target_pixel_size': target_pixelsize,
            'bounding_box_mode': 'intersection',
            'base_vector_path_list': base_vector_path_list,
            'target_projection_wkt': target_projection_wkt,
            'mask_options': mask_options},
        target_path_list=aligned_lulc_raster_path_list,
        dependent_task_list=align_dependent_tasks,
        task_name='align_and_resize_task')

    # calculate total carbon storage
    LOGGER.info('Map all carbon pools to carbon storage rasters.')
    carbon_map_task_lookup = {}
    sum_rasters_task_lookup = {}
    carbon_pool_df = MODEL_SPEC.get_input(
        'carbon_pools_path').get_validated_dataframe(
        args['carbon_pools_path'])
    for scenario_type in valid_scenarios:
        carbon_map_task_lookup[scenario_type] = []
        storage_path_list = []
        for pool_type in ['c_above', 'c_below', 'c_soil', 'c_dead']:
            carbon_pool_by_type = carbon_pool_df[pool_type].to_dict()

            lulc_key = f'aligned_lulc_{scenario_type}'
            storage_key = f'{pool_type}_{scenario_type}'
            LOGGER.info(
                f"Mapping carbon from '{lulc_key}' to '{storage_key}' scenario.")

            carbon_map_task = graph.add_task(
                _generate_carbon_map,
                args=(file_registry[lulc_key], carbon_pool_by_type,
                      file_registry[storage_key]),
                target_path_list=[file_registry[storage_key]],
                dependent_task_list=[align_task],
                task_name=f'carbon_map_{storage_key}')
            storage_path_list.append(file_registry[storage_key])
            carbon_map_task_lookup[scenario_type].append(carbon_map_task)

        output_key = 'c_storage_' + scenario_type
        LOGGER.info(
            "Calculate carbon storage for '%s'", output_key)

        sum_rasters_task = graph.add_task(
            func=pygeoprocessing.raster_map,
            kwargs=dict(
                op=sum_op,
                rasters=storage_path_list,
                target_path=file_registry[output_key],
                target_nodata=_CARBON_NODATA),
            target_path_list=[file_registry[output_key]],
            dependent_task_list=carbon_map_task_lookup[scenario_type],
            task_name='sum_rasters_for_total_c_%s' % output_key)
        sum_rasters_task_lookup[scenario_type] = sum_rasters_task

    # calculate sequestration
    diff_rasters_task_lookup = {}
    if 'alt' in valid_scenarios:
        output_key = 'c_change_bas_alt'
        LOGGER.info("Calculate sequestration scenario '%s'", output_key)

        diff_rasters_task = graph.add_task(
            func=pygeoprocessing.raster_map,
            kwargs=dict(
                op=numpy.subtract,  # c_change = scenario C - baseline C
                rasters=[file_registry['c_storage_alt'],
                         file_registry['c_storage_bas']],
                target_path=file_registry[output_key],
                target_nodata=_CARBON_NODATA),
            target_path_list=[file_registry[output_key]],
            dependent_task_list=[
                sum_rasters_task_lookup['bas'],
                sum_rasters_task_lookup['alt']],
            task_name='diff_rasters_for_%s' % output_key)
        diff_rasters_task_lookup['alt'] = diff_rasters_task

    # calculate net present value
    calculate_npv_tasks = []
    if args['do_valuation']:
        LOGGER.info('Constructing valuation formula.')
        valuation_constant = _calculate_valuation_constant(
            args['lulc_bas_year'],
            args['lulc_alt_year'],
            args['discount_rate'],
            args['rate_change'],
            args['price_per_metric_ton_of_c'])

        if 'alt' in valid_scenarios:
            output_key = 'npv_alt'
            LOGGER.info("Calculating NPV for scenario 'alt'")

            calculate_npv_task = graph.add_task(
                _calculate_npv,
                args=(file_registry['c_change_bas_alt'],
                      valuation_constant, file_registry[output_key]),
                target_path_list=[file_registry[output_key]],
                dependent_task_list=[diff_rasters_task_lookup['alt']],
                task_name='calculate_%s' % output_key)
            calculate_npv_tasks.append(calculate_npv_task)

    summary_dependent_task_list = [sum_rasters_task_lookup['bas']]
    rasters_to_summarize = [
        (file_registry['c_storage_bas'], gettext('Baseline Carbon Storage'),
         u.metric_ton)
    ]
    if args['calc_sequestration']:
        rasters_to_summarize.extend([
            (file_registry['c_storage_alt'], gettext('Alternate Carbon Storage'),
             u.metric_ton),
            (file_registry['c_change_bas_alt'], gettext('Change in Carbon Storage'),
             u.metric_ton)
        ])
        summary_dependent_task_list.extend([
            sum_rasters_task_lookup['alt'],
            diff_rasters_task_lookup['alt']
        ])
    if args['do_valuation']:
        rasters_to_summarize.append(
            (file_registry['npv_alt'], gettext('Net Present Value of Carbon Change'),
             u.currency)
        )
        summary_dependent_task_list.extend(calculate_npv_tasks)
    _ = graph.add_task(
        _generate_summary_results_table,
        args=(rasters_to_summarize, file_registry['summary_csv']),
        target_path_list=[file_registry['summary_csv']],
        dependent_task_list=summary_dependent_task_list,
        task_name='create_summary_csv')

    graph.close()
    graph.join()
    return file_registry.registry


# element-wise sum function to pass to raster_map
def sum_op(*xs): return numpy.sum(xs, axis=0)


def _generate_carbon_map(
        lulc_path, carbon_pool_by_type, out_carbon_stock_path):
    """Generate carbon stock raster by mapping LULC values to carbon pools.

    Args:
        lulc_path (string): landcover raster with integer pixels.
        out_carbon_stock_path (string): path to output raster that will have
            pixels with carbon storage values in them with units of Mg/ha.
        carbon_pool_by_type (dict): a dictionary that maps landcover values
            to carbon storage densities per area (Mg C/Ha).

    Returns:
        None.
    """
    carbon_stock_by_type = dict([
        (lulcid, stock)
        for lulcid, stock in carbon_pool_by_type.items()])

    reclass_error_details = {
        'raster_name': 'LULC', 'column_name': 'lucode',
        'table_name': 'Carbon Pools'}
    utils.reclassify_raster(
        (lulc_path, 1), carbon_stock_by_type, out_carbon_stock_path,
        gdal.GDT_Float32, _CARBON_NODATA, reclass_error_details)


def _calculate_valuation_constant(
        lulc_bas_year, lulc_alt_year, discount_rate, rate_change,
        price_per_metric_ton_of_c):
    """Calculate a net present valuation constant to multiply carbon storage.

    Args:
        lulc_bas_year (int): calendar year for baseline
        lulc_alt_year (int): calendar year for alternate
        discount_rate (float): annual discount rate as a percentage
        rate_change (float): annual change in price of carbon as a percentage
        price_per_metric_ton_of_c (float): currency amount of Mg of carbon

    Returns:
        a floating point number that can be used to multiply a carbon
        storage change value by to calculate NPV.
    """
    n_years = lulc_alt_year - lulc_bas_year
    ratio = (
        1 / ((1 + discount_rate / 100) *
             (1 + rate_change / 100)))
    valuation_constant = (price_per_metric_ton_of_c / n_years)
    # note: the valuation formula in the user's guide uses sum notation.
    # here it's been simplified to remove the sum using the general rule
    # sum(r^k) from k=0 to N  ==  (r^(N+1) - 1) / (r - 1)
    # where N = n_years-1 and r = ratio
    if ratio == 1:
        # if ratio == 1, we would divide by zero in the equation below
        # so use the limit as ratio goes to 1, which is n_years
        valuation_constant *= n_years
    else:
        valuation_constant *= (1 - ratio ** n_years) / (1 - ratio)
    return valuation_constant


def _calculate_npv(c_change_carbon_path, valuation_constant, npv_out_path):
    """Calculate net present value.

    Args:
        c_change_carbon_path (string): path to change in carbon storage over
            time.
        valuation_constant (float): value to multiply each carbon storage
            value by to calculate NPV.
        npv_out_path (string): path to output net present value raster.

    Returns:
        None.
    """
    pygeoprocessing.raster_map(
        op=lambda carbon: carbon * valuation_constant,
        rasters=[c_change_carbon_path],
        target_path=npv_out_path)


def _generate_summary_results_table(raster_list, target_csv_path):
    """Summarize output rasters.

    Args:
        raster_label_path_list (list[tuple]): list of tuples for each output
            raster to summarize, containing:

            * The raster filepath
            * The label to write to the first column of the output CSV
            * The units of the value

        target_csv_path (string): path to output summary CSV.

    Returns:
        None.
    """
    summary_details = []
    for raster_path, label, units in raster_list:
        raster_info = pygeoprocessing.get_raster_info(raster_path)
        nodata = raster_info['nodata'][0]

        # Calculate sum
        raster_sum = 0.0
        for _, block in pygeoprocessing.iterblocks((raster_path, 1)):
            raster_sum += numpy.sum(
                block[~pygeoprocessing.array_equals_nodata(
                        block, nodata)], dtype=numpy.float64)

        # Adjust for units
        pixel_area = abs(numpy.prod(raster_info['pixel_size']))
        # Since each pixel value is in t/ha, ``total`` is in (t/ha * px) = t•px/ha
        # Adjusted sum =
        # ([total] t•px/ha) * ([pixel_area] m^2 / 1 px) * (1 ha / 10000 m^2) = t
        summary_stat = raster_sum * pixel_area / 10000

        summary_details.append({
            'label': label,
            'total': summary_stat,
            'units': units,
            'filename': os.path.basename(raster_path)
        })

    with open(target_csv_path, 'w', newline='') as csvfile:
        writer = csv.writer(csvfile, delimiter=',')
        writer.writerow([gettext('Raster'),
                         gettext('Total'),
                         gettext('Units'),
                         gettext('Filename')])
        for raster_dict in summary_details:
            writer.writerow([raster_dict['label'],
                             raster_dict['total'],
                             raster_dict['units'],
                             raster_dict['filename']])


@validation.invest_validator
def validate(args, limit_to=None):
    """Validate args to ensure they conform to `execute`'s contract.

    Args:
        args (dict): dictionary of key(str)/value pairs where keys and
            values are specified in `execute` docstring.
        limit_to (str): (optional) if not None indicates that validation
            should only occur on the args[limit_to] value. The intent that
            individual key validation could be significantly less expensive
            than validating the entire `args` dictionary.

    Returns:
        list of ([invalid key_a, invalid_keyb, ...], 'warning/error message')
            tuples. Where an entry indicates that the invalid keys caused
            the error message in the second part of the tuple. This should
            be an empty list if validation succeeds.
    """
    return validation.validate(args, MODEL_SPEC)
