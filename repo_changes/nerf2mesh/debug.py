lines = open('nerf/utils.py').readlines() 
lines[636] = "        print('DEBUG images shape:', images.shape)\n        N, C = images.shape[0], images.shape[-1]\n" 
open('nerf/utils.py', 'w').writelines(lines) 
