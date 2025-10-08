#!/bin/bash

# Run script for Sports Sponsorship RL System
# Usage: ./run.sh [mode] [options]

set -e  # Exit on error

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Default values
MODE=${1:-"help"}
CONFIG="configs/default_config.json"
EPISODES=10000
GPUS=1

# Print header
echo -e "${GREEN}========================================${NC}"
echo -e "${GREEN}Sports Sponsorship RL System${NC}"
echo -e "${GREEN}========================================${NC}"

# Function to check if command exists
command_exists() {
    command -v "$1" >/dev/null 2>&1
}

# Check Python installation
if ! command_exists python3; then
    echo -e "${RED}Error: Python 3 is not installed${NC}"
    exit 1
fi

# Check virtual environment
if [ ! -d "venv" ]; then
    echo -e "${YELLOW}Virtual environment not found. Creating...${NC}"
    python3 -m venv venv
    source venv/bin/activate
    pip install --upgrade pip
    pip install -r requirements.txt
else
    source venv/bin/activate
fi

# Main execution based on mode
case $MODE in
    quickstart)
        echo -e "${GREEN}Running quick start tests...${NC}"
        python quickstart.py
        ;;
    
    train)
        echo -e "${GREEN}Starting training...${NC}"
        python main.py \
            --mode train \
            --config $CONFIG \
            --episodes ${2:-$EPISODES} \
            --num-gpus ${3:-$GPUS} \
            --tensorboard \
            --checkpoint-dir checkpoints \
            --log-dir logs
        ;;
    
    train-small)
        echo -e "${GREEN}Starting small training test (100 episodes)...${NC}"
        python main.py \
            --mode train \
            --episodes 100 \
            --batch-size 256 \
            --learning-rate 1e-3 \
            --tensorboard
        ;;
    
    train-distributed)
        echo -e "${GREEN}Starting distributed training...${NC}"
        python main.py \
            --mode train \
            --config $CONFIG \
            --episodes ${2:-$EPISODES} \
            --distributed \
            --num-gpus ${3:-4} \
            --tensorboard \
            --wandb-project sports-sponsorship-rl
        ;;
    
    eval)
        echo -e "${GREEN}Evaluating model...${NC}"
        MODEL=${2:-"checkpoints/best_model.pth"}
        if [ ! -f "$MODEL" ]; then
            echo -e "${RED}Model file not found: $MODEL${NC}"
            exit 1
        fi
        python main.py \
            --mode evaluate \
            --deploy-model $MODEL
        ;;
    
    deploy)
        echo -e "${GREEN}Deploying model as API...${NC}"
        MODEL=${2:-"checkpoints/best_model.pth"}
        PORT=${3:-8080}
        if [ ! -f "$MODEL" ]; then
            echo -e "${RED}Model file not found: $MODEL${NC}"
            exit 1
        fi
        echo -e "${YELLOW}Starting API server on port $PORT${NC}"
        python main.py \
            --mode deploy \
            --deploy-model $MODEL \
            --api-port $PORT
        ;;
    
    demo)
        echo -e "${GREEN}Starting interactive demo...${NC}"
        MODEL=${2:-"checkpoints/best_model.pth"}
        python main.py \
            --mode demo \
            --deploy-model $MODEL
        ;;
    
    hyperopt)
        echo -e "${GREEN}Starting hyperparameter optimization...${NC}"
        python main.py \
            --mode hyperopt \
            --num-gpus ${2:-$GPUS} \
            --log-dir logs/hyperopt
        ;;
    
    tensorboard)
        echo -e "${GREEN}Starting TensorBoard...${NC}"
        tensorboard --logdir logs/ --port ${2:-6006}
        ;;
    
    test)
        echo -e "${GREEN}Running tests...${NC}"
        pytest tests/ -v --cov=. --cov-report=html
        echo -e "${GREEN}Coverage report saved to htmlcov/index.html${NC}"
        ;;
    
    clean)
        echo -e "${YELLOW}Cleaning up...${NC}"
        rm -rf __pycache__ .pytest_cache .coverage htmlcov
        find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
        find . -type f -name "*.pyc" -delete
        echo -e "${GREEN}Cleanup complete${NC}"
        ;;
    
    install)
        echo -e "${GREEN}Installing dependencies...${NC}"
        pip install --upgrade pip
        pip install -r requirements.txt
        echo -e "${GREEN}Installation complete${NC}"
        ;;
    
    download-models)
        echo -e "${GREEN}Downloading pre-trained models...${NC}"
        mkdir -p models
        
        # Download YOLOv8
        if [ ! -f "models/yolov8x.pt" ]; then
            echo "Downloading YOLOv8..."
            wget -P models/ https://github.com/ultralytics/assets/releases/download/v0.0.0/yolov8x.pt
        fi
        
        # Download RoBERTa
        echo "Downloading RoBERTa..."
        python -c "from transformers import RobertaModel, RobertaTokenizer; \
                  RobertaModel.from_pretrained('roberta-large'); \
                  RobertaTokenizer.from_pretrained('roberta-large')"
        
        echo -e "${GREEN}Model download complete${NC}"
        ;;
    
    benchmark)
        echo -e "${GREEN}Running performance benchmark...${NC}"
        python -c "
import time
import torch
from config import SystemConfig
from environment import SponsorshipEnvironment

config = SystemConfig()
env = SponsorshipEnvironment(config)

# Benchmark environment steps
start = time.time()
obs = env.reset()
for _ in range(1000):
    action = env.action_space.sample()
    obs, _, done, _ = env.step(action)
    if done:
        obs = env.reset()
end = time.time()

print(f'Environment: {1000/(end-start):.2f} steps/second')

# Benchmark GPU if available
if torch.cuda.is_available():
    x = torch.randn(1000, 1000).cuda()
    start = time.time()
    for _ in range(1000):
        y = torch.matmul(x, x)
    torch.cuda.synchronize()
    end = time.time()
    print(f'GPU matmul: {1000/(end-start):.2f} ops/second')
"
        ;;
    
    docker-build)
        echo -e "${GREEN}Building Docker image...${NC}"
        docker build -t sports-sponsorship-rl:latest .
        echo -e "${GREEN}Docker image built successfully${NC}"
        ;;
    
    docker-run)
        echo -e "${GREEN}Running in Docker container...${NC}"
        docker run --gpus all -it \
            -v $(pwd)/data:/app/data \
            -v $(pwd)/checkpoints:/app/checkpoints \
            -v $(pwd)/logs:/app/logs \
            -p 8080:8080 \
            sports-sponsorship-rl:latest
        ;;
    
    help|*)
        echo -e "${YELLOW}Usage: ./run.sh [mode] [options]${NC}"
        echo ""
        echo "Available modes:"
        echo "  quickstart          - Run quick start tests"
        echo "  train [episodes]    - Start training (default: 10000 episodes)"
        echo "  train-small         - Quick training test (100 episodes)"
        echo "  train-distributed   - Distributed training with multiple GPUs"
        echo "  eval [model]        - Evaluate a trained model"
        echo "  deploy [model] [port] - Deploy model as API service"
        echo "  demo [model]        - Run interactive demo"
        echo "  hyperopt [gpus]     - Run hyperparameter optimization"
        echo "  tensorboard [port]  - Start TensorBoard server"
        echo "  test               - Run unit tests"
        echo "  clean              - Clean temporary files"
        echo "  install            - Install/update dependencies"
        echo "  download-models    - Download pre-trained models"
        echo "  benchmark          - Run performance benchmark"
        echo "  docker-build       - Build Docker image"
        echo "  docker-run         - Run in Docker container"
        echo "  help               - Show this help message"
        echo ""
        echo "Examples:"
        echo "  ./run.sh quickstart"
        echo "  ./run.sh train 5000"
        echo "  ./run.sh eval checkpoints/best_model.pth"
        echo "  ./run.sh deploy checkpoints/model.pth 8080"
        ;;
esac

echo -e "${GREEN}========================================${NC}"
