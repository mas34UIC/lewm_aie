"""Simulator flags and best-effort diagnostics; no simulator is launched here."""
import shutil


def aie_flags(cycle_limit=None, display_interval_ns=10000, hang_detect_ns=None):
    if cycle_limit is not None and cycle_limit <= 0:
        raise ValueError('cycle limit must be positive when supplied')
    if display_interval_ns < 0:
        raise ValueError('display interval must be nonnegative (0 disables timestamps)')
    if hang_detect_ns is not None and hang_detect_ns != -1 and hang_detect_ns <= 0:
        raise ValueError('hang detection must be positive, or -1 to disable')
    flags = ['--profile']
    if display_interval_ns:
        flags.append(f'--display-run-interval={display_interval_ns}')
    if cycle_limit is not None:
        flags.append(f'--simulation-cycle-timeout={cycle_limit}')
    if hang_detect_ns is not None:
        flags.append(f'--hang-detect-time={hang_detect_ns}')
    return ' '.join(flags)


def archive_diagnostics(project, archive, mode):
    """Preserve logs even when capture validation fails; tolerate old builds."""
    destination = archive.with_name(archive.name+'_diagnostics')
    destination.mkdir(parents=True, exist_ok=True)
    files = [project/name for name in ('log','AIESimulator.log','AIECompiler.log','Map_Report.csv','aie_pipeline.json')]
    profiles = sorted((project/f'{mode}simulator_output').glob('profile_funct*.txt'))
    for path in files+profiles:
        if path.is_file():
            shutil.copyfile(path,destination/path.name)
    # Retain run summaries and FIFO reports for evaluation-mode inspection.
    for base in (project/f'{mode}simulator_output', project/'Work/reports'):
        if base.exists():
            for path in base.rglob('*'):
                if path.is_file() and (path.suffix=='.run_summary' or any(term in path.name.lower() for term in ('fifo','memory','mapping','bank'))):
                    target=destination/path.relative_to(project)
                    target.parent.mkdir(parents=True,exist_ok=True)
                    shutil.copyfile(path,target)
    compiler_temp=project/'Work/temp'
    for path in sorted(compiler_temp.glob('*.json')):
        temp_target=destination/'Work_temp'
        temp_target.mkdir(exist_ok=True)
        shutil.copyfile(path,temp_target/path.name)
    return diagnostic_summary(project, mode)


def diagnostic_summary(project, mode):
    lines=[]
    for name in ('log','AIESimulator.log'):
        path=project/name
        if not path.exists(): continue
        text=path.read_text(errors='replace')
        commands=[line for line in text.splitlines() if line.lstrip().startswith('aiesimulator ')]
        if commands: lines.append('Recorded simulator command: '+commands[-1])
        finished=[line for line in text.splitlines() if 'Simulation Finished' in line and 'Total Simulation time' in line]
        if finished:
            lines.append(f'{name}: {finished[-1].strip()}')
            break
    seen=set()
    for path in sorted((project/f'{mode}simulator_output').glob('profile_funct*.txt')):
        for line in path.read_text(errors='replace').splitlines():
            if not any(name in line for name in ('rollout_scatter','rollout_gather','rollout_controller')):
                continue
            fields=line.split()
            # Summary tables have percent columns; caller tables do not.
            if len(fields)<16 or not fields[0].isdigit() or not fields[2].endswith('%'):
                continue
            symbol=fields[-1]; key=(path.name,symbol)
            if key in seen: continue
            seen.add(key)
            lines.append(f'Profile {path.name}: {symbol}: calls={fields[0]}, average cycles={fields[4]}, min={fields[3]}, max={fields[5]}')
    if seen:
        lines.append('Function cycles include blocking waits; controller time overlaps adapter/dense execution. Do not sum these costs. Detailed stalls require execution tracing.')
    return lines
