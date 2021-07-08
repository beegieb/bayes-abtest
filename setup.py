from distutils.core import setup

version = '1.3.0'

setup(
    name='bayes_abtest',
    packages=['bayes_abtest', 'bayes_abtest.models', 'bayes_abtest.scoring', 'bayes_abtest.abtests'],
    version=version,
    description='Python package for Bayesian Tests / AB Testing.',
    url='https://github.com/beegieb/bayes-abtest',
    ## todo: download_url='https://github.com/beegieb/bayes-abtest/archive/{}.tar.gz'.format(version),
    keywords=['python', 'bayesian', 'AB', 'test'],
    classifiers=[
        'Programming Language :: Python',
        'Intended Audience :: Developers',
        'Programming Language :: Python :: 2.7',
        'Programming Language :: Python :: 3.6',
        'Programming Language :: Python :: 3.7',
        'Programming Language :: Python :: 3.8',
        'Programming Language :: Python :: 3.9',
        'Topic :: Scientific/Engineering :: Mathematics',
        'Topic :: Scientific/Engineering :: Visualization',
    ],
    install_requires=[
        'numpy',
        'scipy'
    ],
)
