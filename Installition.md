# mpimpy installation
You can install mPimPy via pip.

```bash
pip install mpimpy
```


# pimtorch installation
Currently, mpimpy torch version is in development, and it can only be installed from the source code.
    
```bash
git clone -b pimtorch https://github.com/lanceyang694/mpimpy.git

cd mpimpy

#---------------------------------------------------
#       method 1: write code in this dictionary
#---------------------------------------------------
# install the package
pip install -r requirements.txt

# change to the files in pimtorch
cd pimtorch
# new files in this dictionary and run

#---------------------------------------------------
#       method 2: install the package
#---------------------------------------------------
# install the package
python setup.py install

#---------------------------------------------------
#       method 3: install the package by pip
#---------------------------------------------------
cd dist
pip install pimtorch-0.1.1-py3-none-any.whl
```
