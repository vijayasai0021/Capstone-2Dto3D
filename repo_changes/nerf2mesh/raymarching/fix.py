content = open('setup.py').read() 
content = content.replace('c++14', 'c++17') 
open('setup.py', 'w').write(content) 
print('Fixed!' if 'c++17' in content else 'FAILED') 
