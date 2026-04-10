lines = open('nerf/provider.py').readlines() 
for i, l in enumerate(lines[200:260]): 
    print(i+201, l, end='') 
