lines = open('nerf/utils.py').readlines() 
for i, l in enumerate(lines[655:685]): 
    print(i+656, l, end='') 
