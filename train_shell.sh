#!/bin/bash

# Auto-resume training script
# Automatically detects the latest checkpoint and restarts training on OOM

# Configuration parameters
CONFIG_FILE="train_config.yaml"
SAVE_DIR=""
PROJECT_NAME="T4G-DAVIS-SFT"
EXP_NAME="correctR35_refiner"
FULL_CHECKPOINT_DIR="${SAVE_DIR}/${PROJECT_NAME}/${EXP_NAME}/full"
CUDA_VISIBLE_DEVICES="" # 3,4,5,6,7,8,9


# Activate conda environment
conda activate track4gen

# Create log directory
mkdir -p 'tmp/train_logs'

# Initialize batch_size
CURRENT_BATCH_SIZE=$(grep "^batch_size:" "$CONFIG_FILE" | awk '{print $2}')
echo "Initial batch_size: $CURRENT_BATCH_SIZE"

# Function: Find the latest checkpoint file
find_latest_checkpoint() {
    local checkpoint_dir="$1"
    # Find the latest .ckpt file (sorted by modification time)
    local latest_ckpt=$(find "$checkpoint_dir" -name "*.ckpt" -type f -printf '%T@ %p\n' 2>/dev/null | sort -n | tail -1 | cut -d' ' -f2-)

    if [ -n "$latest_ckpt" ] && [ -f "$latest_ckpt" ]; then
        echo "$latest_ckpt"
        return 0
    else
        echo ""
        return 1
    fi
}

# Function: Update resume_from_checkpoint in the config file
update_config_resume_path() {
    local config_file="$1"
    local checkpoint_path="$2"

    # Use sed to update resume_from_checkpoint in the YAML file
    # Note: YAML format requires maintaining indentation
    if [ -n "$checkpoint_path" ]; then
        sed -i "s|^resume_from_checkpoint: .*|resume_from_checkpoint: \"$checkpoint_path\"|" "$config_file"
        echo "Config file updated, resume_from_checkpoint: $checkpoint_path"
    else
        sed -i "s|^resume_from_checkpoint: .*|resume_from_checkpoint: null|" "$config_file"
        echo "No checkpoint file found, starting training from scratch"
    fi
}

# Function: Clean up GPU memory and wait
cleanup_and_wait() {
    echo "Cleaning GPU memory..."
    python -c "
import torch
import gc
# Force clear all GPU caches
for i in range(torch.cuda.device_count()):
    torch.cuda.set_device(i)
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
gc.collect()
print('GPU memory cleanup completed')
"

    # Extra wait time for system stability
    sleep 15

    # Try to kill any remaining processes
    pkill -f "python src/train.py" 2>/dev/null || true
    sleep 5
}

# Memory optimization parameters
OOM_RETRY_COUNT=0
MAX_OOM_RETRIES=3
CURRENT_BATCH_SIZE=1

# Function: Reduce batch size
reduce_batch_size() {
    if [ $CURRENT_BATCH_SIZE -gt 1 ]; then
        CURRENT_BATCH_SIZE=$((CURRENT_BATCH_SIZE / 2))
        echo "Reducing batch_size to: $CURRENT_BATCH_SIZE"

        # Update batch_size in the config file
        sed -i "s/^batch_size: .*/batch_size: $CURRENT_BATCH_SIZE/" "$CONFIG_FILE"
        echo "Updated batch_size in config file to: $CURRENT_BATCH_SIZE"
    else
        echo "batch_size is already at minimum value of 1, cannot reduce further"
    fi
}

# Main training loop
while true; do
    echo "========================================"
    echo "Starting training loop $(date)"

    # Find the latest checkpoint
    LATEST_CHECKPOINT=$(find_latest_checkpoint "$FULL_CHECKPOINT_DIR")

    if [ -n "$LATEST_CHECKPOINT" ]; then
        echo "Found latest checkpoint: $LATEST_CHECKPOINT"
        # Check if checkpoint file is complete (larger than 1MB)
        if [ $(stat -f%z "$LATEST_CHECKPOINT" 2>/dev/null || stat -c%s "$LATEST_CHECKPOINT" 2>/dev/null) -gt 1048576 ]; then
            update_config_resume_path "$CONFIG_FILE" "$LATEST_CHECKPOINT"
        else
            echo "Checkpoint file is too small, may be corrupted, skipping"
            update_config_resume_path "$CONFIG_FILE" ""
        fi
    else
        echo "No checkpoint file found, starting training from scratch"
        update_config_resume_path "$CONFIG_FILE" ""
    fi

    # Clean up GPU memory
    cleanup_and_wait

    # Start training with memory optimization environment variables
    echo "Starting training..."
    export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True,max_split_size_mb:512"
    export CUDA_LAUNCH_BLOCKING=0
    export TORCH_USE_CUDA_DSA=1

    # Redirect training output to log file for error detection
    LOG_FILE="tmp/train_logs/train_$(date +%Y%m%d_%H%M%S).log"
    echo "Training log will be saved to: $LOG_FILE"
    CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES python src/train.py --config $CONFIG_FILE 2>&1 | tee "$LOG_FILE"

    # Check exit code
    EXIT_CODE=$?
    echo "Training exit code: $EXIT_CODE"

    # Check for OOM errors (by examining training log)
    OOM_DETECTED=false
    if [ -f "$LOG_FILE" ] && grep -q "CUDA out of memory\|OutOfMemoryError\|torch.OutOfMemoryError" "$LOG_FILE"; then
        OOM_DETECTED=true
        echo "CUDA OOM error detected!"
    fi

    # If exit code is 0 (normal termination), break the loop
    if [ $EXIT_CODE -eq 0 ] && [ "$OOM_DETECTED" = false ]; then
        echo "Training completed successfully!"
        break
    fi

    # Check if this is an error that requires retry
    if [ $EXIT_CODE -eq 137 ] || [ $EXIT_CODE -eq 134 ] || [ "$OOM_DETECTED" = true ]; then
        OOM_RETRY_COUNT=$((OOM_RETRY_COUNT + 1))
        echo "Detected OOM or other memory error (retry count: $OOM_RETRY_COUNT/$MAX_OOM_RETRIES)..."

        if [ $OOM_RETRY_COUNT -ge $MAX_OOM_RETRIES ]; then
            echo "OOM retry limit reached, attempting to reduce batch_size..."
            reduce_batch_size
            OOM_RETRY_COUNT=0  # Reset counter
        fi

        sleep 60  # Wait longer for system recovery
    elif [ $EXIT_CODE -eq 1 ]; then
        echo "General error detected, checking if retry is needed..."
        sleep 20
    else
        echo "Unknown error (exit code: $EXIT_CODE), preparing to retry..."
        sleep 20
    fi

    echo "Restarting training in 10 seconds..."
    sleep 10
done

# Run evaluation after training completes
echo "Training completed, starting evaluation..."

