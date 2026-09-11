#!/bin/bash

# Script to set ACLs on a folder recursively
# Usage: ./set_acls.sh <comma-separated-users> <folder-path>

set -euo pipefail

# Check if correct number of arguments provided
if [ $# -ne 2 ]; then
    echo "Usage: $0 <comma-separated-users> <folder-path>"
    echo "Example: $0 alice,bob,charlie /path/to/folder"
    exit 1
fi

USERS="$1"
FOLDER="$2"

# Check if folder exists
if [ ! -d "$FOLDER" ]; then
    echo "Error: Folder '$FOLDER' does not exist"
    exit 1
fi

# Check if setfacl is available
if ! command -v setfacl &> /dev/null; then
    echo "Error: setfacl command not found. Please install acl package"
    exit 1
fi

echo "Setting ACLs on folder: $FOLDER"
echo "Users with edit access: $USERS"
echo ""

# Convert comma-separated list to array
IFS=',' read -ra USER_ARRAY <<< "$USERS"

# Validate that users exist
for user in "${USER_ARRAY[@]}"; do
    if ! id "$user" &> /dev/null; then
        echo "Warning: User '$user' does not exist on this system"
    fi
done

echo "Removing existing ACLs..."
setfacl -R -b "$FOLDER"

echo "Setting base permissions..."
# Set base permissions: owner rwx, group r-x, others r-x
chmod -R u=rwX,g=rX,o=rX "$FOLDER"

echo "Setting ACLs for specified users..."
# Set ACLs for each user to have read, write, and execute permissions
for user in "${USER_ARRAY[@]}"; do
    echo "  - Granting rwX to $user"
    # Current files/directories
    setfacl -R -m "u:${user}:rwX" "$FOLDER"
    # Default ACLs for new files/directories
    setfacl -R -m "d:u:${user}:rwX" "$FOLDER"
done

# Set default permissions for new files
# Owner gets rwx, group gets r-x, others get r-x
echo "Setting default ACLs for new files..."
setfacl -R -m "d:u::rwX" "$FOLDER"
setfacl -R -m "d:g::rX" "$FOLDER"
setfacl -R -m "d:o::rX" "$FOLDER"