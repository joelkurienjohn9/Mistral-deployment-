# Build Instructions

## Optimized Multi-Stage Build

The Dockerfile is now optimized with multiple stages for faster rebuilds:

### Build Stages

1. **base** - System dependencies (rarely changes)
2. **dependencies** - Python packages (changes when requirements.txt changes)
3. **vllm-install** - vLLM installation (changes when version updates)
4. **final** - Application code (changes frequently)

### Build Benefits

✅ **First build**: ~10-15 minutes (downloads everything)
✅ **Code changes**: <10 seconds (only rebuilds final stage)
✅ **Requirements change**: ~3-5 minutes (rebuilds from dependencies stage)
✅ **vLLM version change**: ~2-3 minutes (rebuilds from vllm-install stage)

## Build Options

### Option 1: Full Production Build (Recommended for deployment)

```bash
docker-compose -f docker-compose-extended.yml build
```

**Pros:**
- Full control over dependencies
- Reproducible builds
- All features included

**Cons:**
- First build takes 10-15 minutes
- Larger image size (~15GB)

### Option 2: Fast Development Build (Recommended for development)

```bash
# Edit docker-compose-extended.yml: change dockerfile: Dockerfile to dockerfile: Dockerfile.dev
docker-compose -f docker-compose-extended.yml build
```

**Pros:**
- Much faster build (~2-3 minutes)
- Uses official vLLM image as base
- Smaller image size (~10GB)

**Cons:**
- Less control over base dependencies
- Tied to vLLM's official image versions

### Option 3: No Build (Use official vLLM directly)

Just use the original `docker-compose.yml` if you don't need custom extensions.

## Rebuild Scenarios

### When you change Python code (vllm_server.py, function_calling.py, image_caption.py)

```bash
# Fast rebuild - only rebuilds final stage
docker-compose -f docker-compose-extended.yml build vllm-extended

# Even faster - just restart (if code is mounted as volume)
docker-compose -f docker-compose-extended.yml restart vllm-extended
```

**Time**: <10 seconds

### When you change requirements.txt

```bash
docker-compose -f docker-compose-extended.yml build --no-cache vllm-extended
```

**Time**: ~3-5 minutes (only rebuilds affected stages)

### When you want to force full rebuild

```bash
docker-compose -f docker-compose-extended.yml build --no-cache vllm-extended
```

**Time**: ~10-15 minutes

## Build Optimization Tips

### 1. Use BuildKit for Parallel Builds

```bash
DOCKER_BUILDKIT=1 docker-compose -f docker-compose-extended.yml build
```

### 2. Keep Code Mounted as Volume (Development)

Uncomment these lines in `docker-compose-extended.yml`:

```yaml
volumes:
  - ./vllm_server.py:/app/vllm_server.py
  - ./function_calling.py:/app/function_calling.py
  - ./image_caption.py:/app/image_caption.py
```

Then you can edit code without rebuilding!

### 3. Pre-pull Base Images

```bash
docker pull nvidia/cuda:12.1.0-devel-ubuntu22.04
docker pull vllm/vllm-openai:v0.5.4
```

### 4. Use Docker Layer Caching

If using CI/CD, configure layer caching:

```bash
docker buildx build \
  --cache-from type=registry,ref=your-registry/vllm-extended:cache \
  --cache-to type=registry,ref=your-registry/vllm-extended:cache,mode=max \
  -f Dockerfile \
  .
```

## Troubleshooting Slow Builds

### Problem: Every build downloads everything

**Solution**: Check Docker's build cache:

```bash
# Check cache usage
docker system df

# If cache is full, clean old images
docker image prune -a

# But keep our build cache
docker images | grep vllm-extended
```

### Problem: Build is slow even with cache

**Possible causes:**
1. BuildKit not enabled
2. requirements.txt keeps changing
3. .dockerignore not excluding files properly

**Solutions:**

```bash
# Enable BuildKit (Windows PowerShell)
$env:DOCKER_BUILDKIT=1

# Check what files are being copied
docker build --no-cache -f Dockerfile . 2>&1 | Select-String "COPY"

# Verify .dockerignore is working
docker build --no-cache -f Dockerfile . 2>&1 | Select-String "Sending build context"
# Should show: "Sending build context" with small size (<100KB)
```

### Problem: Out of disk space

```bash
# Clean up
docker system prune -a --volumes

# But keep our current image
docker tag tgwu-vllm-extended:latest tgwu-vllm-extended:backup
docker system prune -a
docker tag tgwu-vllm-extended:backup tgwu-vllm-extended:latest
```

## Image Size Comparison

- **Original vLLM image**: ~8GB
- **Full production build**: ~15GB
- **Dev build**: ~10GB
- **Code changes only**: No size increase!

## Next Steps

After building, see [QUICKSTART.md](QUICKSTART.md) for usage instructions.

