"""Anatomical identifiers are infrastructure, never cognitive function labels."""
GROUPS = {
    'body': ('head', 'neck', 'chest', 'abdomen', 'pelvis', 'left_arm', 'right_arm',
             'left_leg', 'right_leg', 'skin', 'skeletal_muscles', 'bones',
             'endocrine_glands', 'peripheral_nerves', 'immune_tissue'),
    'head': ('brain', 'brainstem', 'eyes', 'ears', 'nose', 'mouth'),
    'neck': ('spinal_cord',),
    'chest': ('heart', 'left_lung', 'right_lung', 'breasts', 'blood_vessels'),
    'abdomen': ('stomach', 'liver', 'kidneys', 'intestines'),
    'pelvis': ('bladder', 'reproductive_system'),
    'reproductive_system': ('left_ovary', 'right_ovary', 'fallopian_tubes', 'uterus',
                            'endometrium', 'cervix', 'vagina', 'external_genital_tissue'),
    'left_arm': ('left_hand',), 'right_arm': ('right_hand',),
    'left_leg': ('left_foot',), 'right_leg': ('right_foot',),
}
PARENTS = {'body': None}
for parent, children in GROUPS.items(): PARENTS.update({child: parent for child in children})

def canonical(region):
    if not isinstance(region, str): raise ValueError('region must be a string')
    region = region.replace('-', '_').lower()
    if region not in PARENTS: raise ValueError('unknown body region: ' + region)
    return region

def anatomy():
    return [{'id': region, 'parent': parent, 'label': region.replace('_', ' ').title()}
            for region, parent in PARENTS.items()]

def tissues():
    return {node['id']: {**node, 'integrity': 1., 'perfusion': .8, 'oxygenation': .98,
                         'inflammation': 0., 'swelling': 0., 'nociception': 0.,
                         'nerve_activity': 0., 'temperature': 36.8, 'pain': 0.,
                         'last_update_tick': 0} for node in anatomy()}
