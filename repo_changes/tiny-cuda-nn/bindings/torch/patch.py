content = open("setup.py", "r").read()
old = "base_nvcc_flags = ["
new = 'base_nvcc_flags = ["-allow-unsupported-compiler",'
content = content.replace(old, new, 1)
open("setup.py", "w").write(content)
print("Patched!" if "-allow-unsupported-compiler" in content else "FAILED")
