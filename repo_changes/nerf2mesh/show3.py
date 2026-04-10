lines = open('nerf/utils.py').readlines() 
for i, l in enumerate(lines[620:645]): 
    print(i+621, l, end='') 
