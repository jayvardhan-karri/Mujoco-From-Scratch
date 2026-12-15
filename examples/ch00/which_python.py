# Which Python is running this script? Run it with different interpreters and compare.
import sys

print("executable :", sys.executable)            # the python.exe that is running
print("version    :", sys.version.split()[0])    # e.g. 3.12.13
print("prefix     :", sys.prefix)                # the environment (a venv, if active)
print("base_prefix:", sys.base_prefix)           # the installation the venv was made from
print("in a venv? :", sys.prefix != sys.base_prefix)
