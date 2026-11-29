#!/bin/bash
# ------------------------------------------------------------------
# RLMaster - setup Minecraft server (Paper 1.21.4 + RL plugins)
# Chay tren VM/Linux container:  bash setup.sh
# (root la du, khong can sudo)
# ------------------------------------------------------------------
set -e
cd "$(dirname "$0")"

echo "== [1/5] Cài Java 21 (neu chua co) =="
if ! command -v java >/dev/null || java -version 2>&1 | awk -F'"' '/version/ {split($2,v,"."); if (v[1] < 21) exit 0; exit 1}'; then
  echo "   (thread Java >=21, cai openjdk-21...)"
  apt-get update -qq && apt-get install -y -qq openjdk-21-jre-headless
fi
java -version

echo "== [2/5] Tai Paper 1.21.4 =="
VER=1.21.4
PB=$(curl -s "https://fill.papermc.io/v3/projects/paper/versions/$VER/builds" | python3 -c "import sys,json; print(json.load(sys.stdin)[0]['downloads']['server:default']['url'])" 2>/dev/null)
if [ -z "$PB" ]; then echo "LOI: khong lay duoc link Paper"; exit 1; fi
curl -sL -o paper.jar "$PB"
echo "   paper.jar: $(ls -lh paper.jar | awk '{print $5}')"

echo "== [3/5] Cau hinh server =="
echo "eula=true" > eula.txt
cat > server.properties << 'EOF'
online-mode=false
spawn-protection=0
motd=RLMaster Bot Server
level-type=minecraft:flat
generator-settings={"layers":[{"block":"minecraft:bedrock","height":1},{"block":"minecraft:stone","height":2},{"block":"minecraft:grass_block","height":1}],"biome":"minecraft:plains"}
view-distance=6
difficulty=peaceful
EOF
mkdir -p plugins
cp -f plugins/RLMaster.jar plugins/RLSteve.jar plugins/ 2>/dev/null || true
echo "   plugins: $(ls plugins/*.jar 2>/dev/null)"

echo "== [4/5] Chay server (background) =="
nohup java -Xmx2G -jar paper.jar nogui --port 25565 > server.log 2>&1 &
echo "   pid $!"
sleep 20

echo "== [5/5] Xong! =="
echo "  * Log:      tail -f server.log"
echo "  * Lua y:    Java 25565 / Geyser tuy chinh them neu muon mobile"
echo "  * Tunel:    (neu can vao tu xa) dung pinggy: ssh -p 443 -R0:localhost:25565 tcp@a.pinggy.io"
echo "  * RLMaster: /rlmas list"
tail -3 server.log