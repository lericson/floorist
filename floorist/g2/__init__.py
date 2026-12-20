from .. import figcon


figcon.setdefault('start_step',         0)
figcon.setdefault('detect_anomalies',   False)
figcon.setdefault('load',               False)
figcon.setdefault('model_filename',     './model.pt')
figcon.setdefault('accumulate_steps',   1)
figcon.setdefault('start_step',         0)
figcon.setdefault('sliced_tensors',     True)
figcon.setdefault('modalities',         {'context_segments', 'context_gridmap', 'target_segments'})
figcon.setdefault('modality_field_map', {'target_segments':  'predict_segments',
                                         'target_gridmap':   'target_gridmap',
                                         'context_segments': 'input_segments',
                                         'context_gridmap':  'gridmap_cells'})
figcon.setdefault('mask_windows',       False)
