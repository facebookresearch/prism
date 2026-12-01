measure how long rank 0 takes to save a 10 GiB checkpoint with torch.save to /mnt/scratch on a GPU node of 8 ranks, while the other ranks wait, 3 times. Each save must finish within 60 seconds.
