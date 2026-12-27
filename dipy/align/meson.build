cython_sources = ['_moments',
'bundlemin',
'crosscorr',
'expectmax',
'parzenhist',
'sucor_kernels',
'sumsqdiff',
'transforms',
'vector_fields',]

cython_headers = [
  'fused_types.pxd',
  'transforms.pxd',
  'vector_fields.pxd',
]

foreach ext: cython_sources
  extra_args = []
  # Todo: check why it is failing to compile with transforms.pxd
  # C attributes cannot be added in implementation part of extension type
  # defined in a pxd
  # if fs.exists(ext + '.pxd')
  #   extra_args += ['--depfile', meson.current_source_dir() +'/'+ ext + '.pxd', ]
  # endif
  ext_c_args = cython_c_args
  ext_deps = [omp]
  if ext in ['_moments', 'sucor_kernels']
    # a * b + c is not fused into one rounding, so the float32 results are
    # the same on every CPU and compiler. MSVC does not take the flag; its
    # default, /fp:precise, does not fuse them either since Visual Studio 2022.
    ext_c_args += cc.get_supported_arguments('-ffp-contract=off')
  endif
  if ext == 'sucor_kernels'
    ext_deps = []  # no OpenMP: the caller runs blocks of lines in threads
  endif
  py3.extension_module(ext,
    cython_gen.process(ext + '.pyx', extra_args: extra_args),
    c_args: ext_c_args,
    include_directories: [incdir_numpy, inc_local],
    dependencies: ext_deps,
    install: true,
    subdir: 'dipy/align'
  )
endforeach


python_sources = ['__init__.py',
  '_public.py',
  'bbr.py',
  'cpd.py',
  'disco.py',
  'imaffine.py',
  'imwarp.py',
  'metrics.py',
  'reslice.py',
  'scalespace.py',
  'streamlinear.py',
  'streamwarp.py',
  'sucor.py',
  'sucor_eddy.py',
  'sucor_webgpu.py',
  'utils.py',
  ]


# GPU kernel source, compiled at runtime
kernel_sources = ['sucor_kernels.wgsl']

py3.install_sources(
  python_sources + cython_headers + kernel_sources,
  pure: false,
  subdir: 'dipy/align'
)


subdir('tests')
