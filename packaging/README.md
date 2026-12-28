# Windows release packaging

The installer and benchmark command files in this directory are the scripts used in the published binary ZIP. The release ZIP layout consists of `Install.cmd` and a `payload/` folder containing `Run-Benchmark.cmd`, the locally built `portable/` DLL and executable, native source files, Python helper, MIT license, and bilingual documentation. The installer copies the payload into a new absolute destination and never modifies drivers or system settings.
