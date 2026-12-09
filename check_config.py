import os
os.environ['STRUCTURED_METHOD'] = 'json_mode'
import sys
sys.path.insert(0, '.')
from agentic_rag.config import settings
print('structured_method:', settings.structured_method)
with open('.env') as f:
    for line in f:
        if 'STRUCTURED' in line:
            print('.env:', line.strip())
