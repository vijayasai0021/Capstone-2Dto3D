content = open('setup.py').read() 
open('setup.py', 'w').write(content) 
print('Fixed!' if 'c++17' in content else 'FAILED') 
