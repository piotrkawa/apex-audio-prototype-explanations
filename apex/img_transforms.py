def gray(P, Z):
    return 0.5 + P * (Z - 0.5)      

def none(P, Z):
    return Z

img_transforms = {
    "gray": gray,
    "none": none
}

