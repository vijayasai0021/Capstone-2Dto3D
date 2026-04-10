lines = open('nerf/utils.py').readlines() 
for i, l in enumerate(lines[640:660]): 
    print(i+641, l, end='') 
