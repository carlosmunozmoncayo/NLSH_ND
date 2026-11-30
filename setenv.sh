#!/bin/bash

#Set some environment variables for the NLS_ND project
#First check if $CLAW is set
if [ -z "$CLAW" ]; then
    echo "Error: \$CLAW is not set. Please set it to the root directory of your clawpack installation."
    # 'return' when sourced (do not kill the user's shell), 'exit' when executed
    return 1 2>/dev/null || exit 1
fi

# Absolute path of the directory containing this script, independent of the
# directory it is sourced from. (The previous version used $(PWD), which is not
# a command on case-sensitive file systems such as Linux, so NLSH_ND_SRC ended
# up as "/src".)
NLSH_ND_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export NLSH_ND_SRC="$NLSH_ND_ROOT/src"
echo "NLSH_ND_SRC is set to $NLSH_ND_SRC"
