lines = open('nerf/utils.py').readlines() 
lines[635] = "        images = data['images'][..., :4]\n" 
open('nerf/utils.py', 'w').writelines(lines) 
