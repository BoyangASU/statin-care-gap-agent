# Source this ON Sol (do not run it with bash):   source mimic/scripts/sol_connect.sh
# Activates the environment, finds the Thunder instance's URL, sets OPENAI_API_KEY and
# MIMIC_BASE_URL, and checks that the Qwen server answers. Sets SOL_CONNECT_OK=1 on success.
#   INSTANCE=1 source mimic/scripts/sol_connect.sh     to use another Thunder instance id
SOL_CONNECT_OK=0
_inst=${INSTANCE:-0}
_port=${PORT:-8000}

cd ~/statin-mimic || return 1
# shellcheck disable=SC1090
source "/scratch/$USER/venvs/statin/bin/activate" || return 1

# The key is kept on Sol in ~/.vllm_key (readable only by you) and pasted once into each new Thunder machine.
if [ ! -s ~/.vllm_key ]; then
    read -r -p "No ~/.vllm_key yet. Paste the key shown by 'cat ~/vllm_key.txt' on Thunder, or press Enter to create a new one: " _k
    _k=${_k#KEY=}
    if [ -z "$_k" ]; then
        _k=$(openssl rand -hex 16)
        echo "Created a new key. When thunder_server.sh asks for it on Thunder, paste the output of: cat ~/.vllm_key"
    fi
    (umask 077; printf '%s\n' "$_k" > ~/.vllm_key)
fi
OPENAI_API_KEY=$(tr -d '[:space:]' < ~/.vllm_key)
export OPENAI_API_KEY

_uuid=$(tnr ports list 2>/dev/null | sed 's/\x1b\[[0-9;]*m//g' | awk -v id="$_inst" '$1 == id {print $2; exit}')
if [ -z "$_uuid" ]; then
    echo "No Thunder instance $_inst found. Create one with:"
    echo "  tnr create --gpu a6000 --num-gpus 1 --vcpus 8 --template base --disk 100"
    return 1
fi
tnr ports forward "$_inst" --add "$_port" >/dev/null 2>&1 || true   # no-op if already forwarded
export MIMIC_BASE_URL="https://${_uuid}-${_port}.thundercompute.net/v1"

_code=$(curl -s -o /dev/null -w '%{http_code}' --max-time 20 "$MIMIC_BASE_URL/models" \
        -H "Authorization: Bearer $OPENAI_API_KEY")
case "$_code" in
    200) SOL_CONNECT_OK=1; echo "Connected to $MIMIC_BASE_URL" ;;
    401) echo "The server is up but the key does not match. On Thunder run:  RESET_KEY=1 bash ~/thunder_server.sh"
         echo "and paste the output of 'cat ~/.vllm_key' from Sol." ;;
    *)   echo "No answer from $MIMIC_BASE_URL (HTTP $_code). Start the server: tnr connect $_inst, then bash ~/thunder_server.sh" ;;
esac
unset _inst _port _k _uuid _code
