import os
import shutil
import sys
import datetime

def clean(exp_name):
    log_root = './history/{}/{}'.format(get_month_day(), exp_name)
    if os.path.exists(log_root):
        if os.environ.get('GSTU_OVERWRITE') == '1':
            shutil.rmtree(log_root)
        elif sys.stdin is not None and sys.stdin.isatty():
            answer = input('Find folder of the same name {}! Continue?[y/n]'.format(log_root))
            if 'y' not in answer:
                exit(0)
            shutil.rmtree(log_root)
        else:
            # Non-interactive (nohup/tmux pipe/cron): asking would raise EOFError and
            # kill the run at startup. Keep the previous results and reuse the folder;
            # set GSTU_OVERWRITE=1 to delete it instead.
            print('WARNING: {} already exists; reusing it (logs will be appended). '
                  'Set GSTU_OVERWRITE=1 to overwrite instead.'.format(log_root))

    os.makedirs(log_root, exist_ok=True)


def get_all_py_file(root, py_list):
    for name in os.listdir(root):
        path = os.path.join(root, name)
        if os.path.isdir(path):
            if 'history' in name or 'backup' in name or name.startswith('.') or name == '__pycache__':
                continue
            get_all_py_file(path, py_list)
        elif name.endswith('.py'):
            py_list.append(path)


def backup(exp_name):
    backup_root = './history/{}/{}/backup_pyfile'.format(get_month_day(), exp_name)
    os.makedirs(backup_root, exist_ok=True)
    py_list = []
    get_all_py_file('.', py_list)
    print('py_list', py_list)
    for file in py_list:
        # Mirror the source tree so utils/loss.py and model/loss.py cannot clobber
        # each other in a flat destination.
        dest = os.path.join(backup_root, os.path.relpath(file, '.'))
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        shutil.copy(file, dest)

month_day = None
def get_month_day():
    global month_day
    if month_day is None:
        month_day = '{}_{}'.format(datetime.datetime.now().month, datetime.datetime.now().day)
        return month_day
    else:
        return month_day
    # return '{}_{}'.format(datetime.datetime.now().month, datetime.datetime.now().day)
