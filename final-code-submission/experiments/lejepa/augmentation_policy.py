"""Resolve historical implicit augmentation defaults without importing Torch."""
import math


def resolve_augmentation(config):
    c = config
    policy = {k: c[k] for k in ('global_views', 'local_views', 'local_size',
                               'global_scale', 'local_scale', 'jitter',
                               'jitter_probability', 'grayscale_probability',
                               'horizontal_flip', 'vertical_flip')}
    defaults = dict(global_size=96, crop_ratio=[0.9, 1.1], jitter_hue=0.02,
                    jitter_contrast=c['jitter'], jitter_saturation=c['jitter'],
                    blur_probability=0.0, blur_kernel=7, blur_sigma=[0.1, 2.0],
                    solarization_probability=0.0, solarization_threshold=128)
    policy.update({k: c.get(k, v) for k, v in defaults.items()})
    if 'degradation_probability' in c:
        policy['degradation_probability'] = c['degradation_probability']
        if not 0 <= policy['degradation_probability'] <= 1:
            raise ValueError('degradation_probability must be a probability')
    for key in ('jitter_probability', 'grayscale_probability', 'horizontal_flip',
                'vertical_flip', 'blur_probability', 'solarization_probability'):
        if not 0 <= policy[key] <= 1:
            raise ValueError(f'{key} must be a probability')
    for key in ('global_scale', 'local_scale', 'crop_ratio', 'blur_sigma'):
        lo, hi = policy[key]
        if not (math.isfinite(lo) and math.isfinite(hi) and 0 < lo <= hi):
            raise ValueError(f'Invalid range: {key}')
        if key.endswith('_scale') and hi > 1:
            raise ValueError('Crop area fractions must not exceed one')
    if type(policy['local_views']) is not int or policy['local_views'] < 0:
        raise ValueError('local_views must be a nonnegative integer')
    for key in ('global_views', 'global_size', 'local_size', 'blur_kernel'):
        if type(policy[key]) is not int or policy[key] < 1:
            raise ValueError(f'{key} must be a positive integer')
    if policy['blur_kernel'] % 2 != 1:
        raise ValueError('Blur kernel must be odd')
    for key in ('jitter', 'jitter_contrast', 'jitter_saturation', 'jitter_hue'):
        if not math.isfinite(policy[key]) or policy[key] < 0:
            raise ValueError(f'Invalid jitter magnitude: {key}')
    if policy['jitter_hue'] > 0.5 or not 0 <= policy['solarization_threshold'] <= 255:
        raise ValueError('Invalid hue or PIL solarization threshold')
    return policy


def augmentation_metadata(config):
    metadata = dict(parameters=resolve_augmentation(config),
                order=['random_resized_crop', 'horizontal_flip', 'vertical_flip',
                       'random_apply_color_jitter', 'grayscale', 'optional_blur',
                       'optional_solarization', 'to_tensor', 'imagenet_normalize'],
                interpolation='bilinear', antialias=True, rotations='none',
                other_geometry='none', input='RGB PIL uint8',
                normalization_mean=[0.485, 0.456, 0.406],
                normalization_std=[0.229, 0.224, 0.225])
    if metadata['parameters'].get('degradation_probability'):
        from .degradation import SEVERITIES
        metadata['order'].insert(-2, 'random_degradation')
        metadata['degradation'] = dict(
            source='independent local variant', sampling='independent per global and local view',
            choice='one operation uniformly conditional on application',
            severity_ranges=SEVERITIES, severity_sampling='uniform, inclusive integers for JPEG',
            resize='Pillow BOX down, bilinear up, dimensions rounded to nearest pixel',
            blur='Pillow GaussianBlur radius in pixels',
            noise='independent Gaussian RGB noise, sigma as fraction of 255, rounded and clipped',
            jpeg='Pillow JPEG round trip, 4:2:0 chroma subsampling')
    return metadata
