import psutil
target="import cellrank as cr; print(cr.__version__); print([n for n in dir(cr.estimators) if not n.startswith('_')])"
for p in psutil.process_iter():
    try:
        if p.name().lower()=='python.exe' and target in p.cmdline():print(p.pid,p.cmdline())
    except (psutil.AccessDenied,psutil.NoSuchProcess):pass
