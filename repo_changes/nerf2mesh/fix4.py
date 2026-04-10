content = open('nerf/utils.py').read() 
old = "        images = data['images'] # [H, W, 3/4]" 
new = "        images = data['images'][..., :4] # [H, W, 3/4] force max 4 channels" 
content = content.replace(old, new) 
open('nerf/utils.py', 'w').write(content) 
print('Done' if 'force max 4 channels' in open('nerf/utils.py').read() else 'FAILED') 
