content = open('models.py').read() 
content = content.replace('from inplace_abn import InPlaceABN', 'from torch.nn import BatchNorm2d as InPlaceABN') 
open('models.py', 'w').write(content) 
