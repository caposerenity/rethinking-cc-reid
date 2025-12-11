import sys
import os


input_path = 'models/v1-5-pruned.ckpt'
output_path = 'models/v1-5-vae.ckpt'

import torch



pretrained_weights = torch.load(input_path)
if 'state_dict' in pretrained_weights:
    pretrained_weights = pretrained_weights['state_dict']

target_dict = {'state_dict': {}}
for k in pretrained_weights.keys():
    if 'first_stage_model' not in k:
        continue
    target_dict['state_dict'][k.replace('first_stage_model.', '')] = pretrained_weights[k] #.replace('first_stage_model.', '')

torch.save(target_dict, output_path)
print('Done.')
