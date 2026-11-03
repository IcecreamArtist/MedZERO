#!/bin/bash
# ============================================================
#  环境重建脚本
#  - 删除 curriculum2
#  - 从 yml 逐包安装到 curriculum-new
# ============================================================

ENV_NAME="medzero-curriculum"
ENV_TO_DELETE="${ENV_TO_DELETE:-}"
YML_FILE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/curriculum_environment.yml"

FAILED_CONDA=()
FAILED_PIP=()

# 颜色
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m'

# 计算节点或直接 `bash install_env.sh` 时多为非登录、非交互 shell，PATH 里没有 conda。
# 可选: export CONDA_INIT_SCRIPT=/path/to/conda.sh 再运行本脚本。
# 若在作业里已 `module load ...`，此处通常已可用；否则尝试常见安装路径的 conda.sh。
if ! command -v conda >/dev/null 2>&1 && [[ -n "${CONDA_INIT_SCRIPT:-}" && -f "$CONDA_INIT_SCRIPT" ]]; then
    # shellcheck source=/dev/null
    . "$CONDA_INIT_SCRIPT"
fi
if ! command -v conda >/dev/null 2>&1; then
    _conda_sh=""
    for _base in "$HOME/miniforge3" "$HOME/miniconda3" "$HOME/mambaforge" "$HOME/anaconda3"; do
        if [[ -f "$_base/etc/profile.d/conda.sh" ]]; then
            _conda_sh="$_base/etc/profile.d/conda.sh"
            break
        fi
    done
    if [[ -n "$_conda_sh" ]]; then
        # shellcheck source=/dev/null
        . "$_conda_sh"
    elif [[ -f "$HOME/.bashrc" ]] && grep -qE '(conda\.sh|conda initialize)' "$HOME/.bashrc" 2>/dev/null; then
        # shellcheck source=/dev/null
        . "$HOME/.bashrc"
    fi
fi
if ! command -v conda >/dev/null 2>&1; then
    echo -e "${RED}未找到 conda 命令。${NC}" >&2
    echo "  在计算节点上请先加载模块，例如: module load anaconda3   （名称以集群文档为准）" >&2
    echo "  然后再运行: bash install_env.sh" >&2
    echo "  或将 Miniforge 装在 ~/miniforge3 等路径，本脚本会自动 source conda.sh。" >&2
    exit 1
fi

echo -e "${BLUE}============================================${NC}"
echo -e "${BLUE}   环境重建脚本启动${NC}"
echo -e "${BLUE}============================================${NC}"
echo ""

# ============================================================
# Step 1: 删除 curriculum2
# ============================================================
echo -e "${BLUE}>>> [Step 1] 删除环境: ${ENV_TO_DELETE:-<skip>}${NC}"

if [[ -n "${ENV_TO_DELETE}" ]] && conda env list | grep -q "^${ENV_TO_DELETE} "; then
    conda env remove -n "$ENV_TO_DELETE" --yes
    echo -e "${GREEN}✓ 已删除 $ENV_TO_DELETE${NC}"
else
    echo -e "${YELLOW}⚠ 环境 $ENV_TO_DELETE 不存在，跳过${NC}"
fi
echo ""

# ============================================================
# Step 2: 解析 yml 文件（用 Python 内嵌脚本）
# ============================================================
echo -e "${BLUE}>>> [Step 2] 解析 yml 文件: $YML_FILE${NC}"

# 用 Python 解析 yml，输出结构化信息
PARSE_RESULT=$(python3 -c "
import sys

yml_file = '$YML_FILE'

# 尝试用 yaml 模块解析
def parse_with_yaml(path):
    import yaml
    with open(path) as f:
        data = yaml.safe_load(f)
    return data

# 如果没有 yaml，用简单文本解析
def parse_with_text(path):
    data = {'channels': [], 'dependencies': []}
    section = None
    pip_section = False
    with open(path) as f:
        for line in f:
            stripped = line.rstrip()
            if not stripped or stripped.strip().startswith('#'):
                continue
            if stripped.startswith('channels:'):
                section = 'channels'
                pip_section = False
            elif stripped.startswith('dependencies:'):
                section = 'dependencies'
                pip_section = False
            elif stripped.startswith('name:'):
                continue
            elif section == 'channels' and stripped.strip().startswith('-'):
                val = stripped.strip().lstrip('-').strip()
                data['channels'].append(val)
            elif section == 'dependencies':
                indent = len(stripped) - len(stripped.lstrip())
                val = stripped.strip().lstrip('-').strip()
                if val.lower().startswith('prefix:'):
                    continue
                if val == 'pip:':
                    pip_section = True
                    data['dependencies'].append({'pip': []})
                elif pip_section and indent >= 4:
                    for d in data['dependencies']:
                        if isinstance(d, dict) and 'pip' in d:
                            d['pip'].append(val)
                else:
                    pip_section = False
                    if val and val != 'pip:':
                        data['dependencies'].append(val)
    return data

try:
    data = parse_with_yaml(yml_file)
except ImportError:
    data = parse_with_text(yml_file)
except Exception as e:
    print(f'PARSE_ERROR:{e}', file=sys.stderr)
    sys.exit(1)

channels = data.get('channels', ['defaults'])
deps = data.get('dependencies', [])

python_ver = '3.10'
conda_pkgs = []
pip_pkgs = []

for d in deps:
    if isinstance(d, str):
        if d.startswith('python'):
            v = d.replace('python', '').lstrip('=').strip()
            if v:
                python_ver = v
        elif d.strip() and d.strip() != 'pip':
            s = d.strip()
            if s.lower().startswith('prefix:'):
                continue
            conda_pkgs.append(s)
    elif isinstance(d, dict) and 'pip' in d:
        for p in (d['pip'] or []):
            if p and p.strip():
                pip_pkgs.append(p.strip())

print('PYTHON_VER=' + python_ver)
print('CHANNELS=' + ' '.join(['-c ' + c.strip() for c in channels if c and str(c).strip()]))
for p in conda_pkgs:
    print('CONDA_PKG=' + p)
for p in pip_pkgs:
    print('PIP_PKG=' + p)
")

if [ $? -ne 0 ]; then
    echo -e "${RED}✗ yml 文件解析失败，请检查文件是否存在和格式是否正确${NC}"
    exit 1
fi

# 解析输出结果
PYTHON_VER=$(echo "$PARSE_RESULT" | grep "^PYTHON_VER=" | cut -d= -f2)
CHANNELS=$(echo "$PARSE_RESULT" | grep "^CHANNELS=" | cut -d= -f2-)
CONDA_PKGS=($(echo "$PARSE_RESULT" | grep "^CONDA_PKG=" | sed 's/^CONDA_PKG=//'))
PIP_PKGS=($(echo "$PARSE_RESULT" | grep "^PIP_PKG=" | sed 's/^PIP_PKG=//'))

echo "  Python 版本   : $PYTHON_VER"
echo "  Channels      : ${CHANNELS:-默认}"
echo "  Conda 包数量  : ${#CONDA_PKGS[@]}"
echo "  Pip 包数量    : ${#PIP_PKGS[@]}"
echo ""

# ============================================================
# Step 3: 创建新环境（已存在则跳过，便于断点续装）
# ============================================================
echo -e "${BLUE}>>> [Step 3] 创建环境: $ENV_NAME (Python $PYTHON_VER)${NC}"

if conda env list | grep -qE "^${ENV_NAME}[[:space:]]"; then
    echo -e "${YELLOW}⚠ 环境 $ENV_NAME 已存在，跳过创建，将在其后继续安装/更新包。${NC}"
else
    conda create -n "$ENV_NAME" python="$PYTHON_VER" $CHANNELS --yes
    if [ $? -ne 0 ]; then
        echo -e "${RED}✗ 创建环境失败，退出${NC}"
        exit 1
    fi
    echo -e "${GREEN}✓ 环境 $ENV_NAME 创建成功${NC}"
fi
echo ""

# ============================================================
# Step 4: 逐个安装 conda 包
# ============================================================
echo -e "${BLUE}>>> [Step 4] 逐个安装 conda 包 (共 ${#CONDA_PKGS[@]} 个)${NC}"
echo ""

CONDA_COUNT=0
for pkg in "${CONDA_PKGS[@]}"; do
    CONDA_COUNT=$((CONDA_COUNT + 1))
    printf "  [%d/%d] conda: %-50s" "$CONDA_COUNT" "${#CONDA_PKGS[@]}" "$pkg"
    
    if conda install -n "$ENV_NAME" "$pkg" $CHANNELS --yes -q --override-channels 2>/dev/null; then
        echo -e "${GREEN}✓${NC}"
    else
        # 尝试不带 override-channels 再试一次
        if conda install -n "$ENV_NAME" "$pkg" --yes -q 2>/dev/null; then
            echo -e "${GREEN}✓ (默认 channel)${NC}"
        else
            echo -e "${RED}✗ 失败${NC}"
            FAILED_CONDA+=("$pkg")
        fi
    fi
done
echo ""

# ============================================================
# Step 5: 逐个安装 pip 包
# ============================================================
echo -e "${BLUE}>>> [Step 5] 逐个安装 pip 包 (共 ${#PIP_PKGS[@]} 个)${NC}"
echo ""

PIP_COUNT=0
for pkg in "${PIP_PKGS[@]}"; do
    PIP_COUNT=$((PIP_COUNT + 1))
    printf "  [%d/%d] pip:   %-50s" "$PIP_COUNT" "${#PIP_PKGS[@]}" "$pkg"
    
    if conda run -n "$ENV_NAME" pip install "$pkg" -q 2>/dev/null; then
        echo -e "${GREEN}✓${NC}"
    else
        echo -e "${RED}✗ 失败${NC}"
        FAILED_PIP+=("$pkg")
    fi
done
echo ""

# ============================================================
# Step 6: 安装结果汇总
# ============================================================
echo -e "${BLUE}============================================${NC}"
echo -e "${BLUE}   安装结果汇总${NC}"
echo -e "${BLUE}============================================${NC}"

TOTAL_FAILED=$(( ${#FAILED_CONDA[@]} + ${#FAILED_PIP[@]} ))

if [ "$TOTAL_FAILED" -eq 0 ]; then
    echo -e "${GREEN}✓ 所有包安装成功！${NC}"
else
    echo -e "${RED}✗ 共 $TOTAL_FAILED 个包安装失败，需要手动处理：${NC}"
    echo ""

    if [ ${#FAILED_CONDA[@]} -gt 0 ]; then
        echo -e "${YELLOW}【失败的 Conda 包】(${#FAILED_CONDA[@]} 个)${NC}"
        for pkg in "${FAILED_CONDA[@]}"; do
            echo "    conda install -n $ENV_NAME $pkg"
        done
        echo ""
    fi

    if [ ${#FAILED_PIP[@]} -gt 0 ]; then
        echo -e "${YELLOW}【失败的 Pip 包】(${#FAILED_PIP[@]} 个)${NC}"
        for pkg in "${FAILED_PIP[@]}"; do
            echo "    conda run -n $ENV_NAME pip install \"$pkg\""
        done
        echo ""
    fi

    # 保存到文件方便查阅
    FAIL_LOG="${TMPDIR:-/tmp}/medzero_curriculum_failed_packages.txt"
    {
        echo "=== 安装失败的包 ($(date)) ==="
        echo ""
        if [ ${#FAILED_CONDA[@]} -gt 0 ]; then
            echo "--- Conda 包 ---"
            for pkg in "${FAILED_CONDA[@]}"; do
                echo "conda install -n $ENV_NAME $pkg"
            done
            echo ""
        fi
        if [ ${#FAILED_PIP[@]} -gt 0 ]; then
            echo "--- Pip 包 ---"
            for pkg in "${FAILED_PIP[@]}"; do
                echo "conda run -n $ENV_NAME pip install \"$pkg\""
            done
        fi
    } > "$FAIL_LOG"
    echo -e "${YELLOW}📄 失败列表已保存至: $FAIL_LOG${NC}"
fi

echo ""
echo -e "${GREEN}脚本执行完毕！${NC}"
echo -e "激活新环境请运行: ${BLUE}conda activate $ENV_NAME${NC}"