cython_sources = [
  'omp',
  ]

cython_headers = [
  'omp.pxd',
  ]

foreach ext: cython_sources
  py3.extension_module(ext,
    cython_gen.process(ext + '.pyx'),
    c_args: cython_c_args,
    include_directories: [incdir_numpy, inc_local],
    dependencies: [omp],
    install: true,
    subdir: 'dipy/accel'
  )
endforeach

python_sources = [
  '__init__.py',
  'multiproc.py',
  'parallel.py',
  'webgpu.py',
  'webgpu_fft.py',
  ]

py3.install_sources(
  python_sources + cython_headers,
  pure: false,
  subdir: 'dipy/accel'
)

subdir('tests')
