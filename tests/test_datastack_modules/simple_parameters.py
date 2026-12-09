from natcap.invest import spec

MODEL_SPEC = spec.ModelSpec(
    inputs=[
        spec.IntegerInput(id='a'),
        spec.StringInput(id='b'),
        spec.FileInput(id='c'),
        spec.SingleBandRasterInput(id='d', units=None),
        spec.WorkspaceInput()],
    outputs=[],
    model_id='simple_model',
    model_title='',
    userguide='',
    module_name=__name__,
    input_field_order=[['a', 'b', 'c', 'd', 'workspace_dir']]
)
