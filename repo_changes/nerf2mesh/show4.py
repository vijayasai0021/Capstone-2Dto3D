lines = open('nerf/provider.py').readlines() 
for i, l in enumerate(lines[315:335]): 
    print(i+316, l, end='') 
