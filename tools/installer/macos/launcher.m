// Finder entry point. Embed CPython for the GUI and leave sys.executable
// pointing to a full, private interpreter for training and analysis workers.
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#import <Foundation/Foundation.h>
#include <unistd.h>

static void check(PyStatus s) {
    if (PyStatus_Exception(s)) Py_ExitStatusException(s);
}

int main(int argc, char **argv) {
    @autoreleasepool {
        NSBundle *bundle = NSBundle.mainBundle;
        NSString *res = bundle.resourcePath;
        NSString *home = [res stringByAppendingPathComponent:@"runtime"];
        NSString *python = [home stringByAppendingPathComponent:@"bin/python3.14"];
        NSString *cache = [NSHomeDirectory() stringByAppendingPathComponent:@"Library/Caches/org.pathologydiva.workbench"];
        NSString *logs = [NSHomeDirectory() stringByAppendingPathComponent:@"Library/Logs/DIVA"];
        for (NSString *path in @[cache, logs]) {
            [NSFileManager.defaultManager createDirectoryAtPath:path withIntermediateDirectories:YES
                                                     attributes:nil error:NULL];
        }
        if (isatty(STDERR_FILENO) == 0 && !getenv("DIVA_DATA")) {
            const char *file = [[logs stringByAppendingPathComponent:@"launch.log"] fileSystemRepresentation];
            FILE *log = fopen(file, "a");
            if (log) {
                dup2(fileno(log), STDERR_FILENO);
                fclose(log);
            }
        }
        if (chdir([[res stringByAppendingPathComponent:@"app"] fileSystemRepresentation]) != 0) return 1;
        unsetenv("PYTHONHOME");
        unsetenv("PYTHONPATH");
        unsetenv("QT_PLUGIN_PATH");
        unsetenv("QT_QPA_PLATFORM_PLUGIN_PATH");
        setenv("PYTHONNOUSERSITE", "1", 1);
        setenv("PYTHONDONTWRITEBYTECODE", "1", 1);
        setenv("NUMBA_CACHE_DIR", [[cache stringByAppendingPathComponent:@"numba"] fileSystemRepresentation], 1);
        setenv("MPLCONFIGDIR", [[cache stringByAppendingPathComponent:@"matplotlib"] fileSystemRepresentation], 1);
        setenv("SSL_CERT_FILE", [[home stringByAppendingPathComponent:
               @"lib/python3.14/site-packages/certifi/cacert.pem"] fileSystemRepresentation], 0);

        PyConfig config;
        PyConfig_InitIsolatedConfig(&config);
        config.write_bytecode = 0;
        config.parse_argv = 0;
        check(PyConfig_SetBytesArgv(&config, argc, argv));
        check(PyConfig_SetBytesString(&config, &config.home, home.fileSystemRepresentation));
        check(PyConfig_SetBytesString(&config, &config.executable, python.fileSystemRepresentation));
        check(PyConfig_SetBytesString(&config, &config.run_module, "workbench"));
        check(Py_InitializeFromConfig(&config));
        PyConfig_Clear(&config);
        return Py_RunMain();
    }
}
