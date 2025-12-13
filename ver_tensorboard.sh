#!/bin/bash
# Script para ejecutar TensorBoard correctamente con PPO y DQN
echo "======================================================================="
echo "VISUALIZADOR DE LOGS CON TENSORBOARD"
echo "======================================================================="
echo ""
echo "Iniciando TensorBoard..."
echo "Accede a: http://localhost:6006"
echo ""
echo "Opciones disponibles en TensorBoard:"
echo "  - SCALARS: Ver curvas de aprendizaje"
echo "  - HISTOGRAMS: Ver distribuciones"
echo "  - DISTRIBUTIONS: Ver evolución de pesos"
echo ""
echo "Para ver solo PPO o DQN, selecciona en el menú izquierdo"
echo ""
echo "Presiona Ctrl+C para detener TensorBoard"
echo ""
echo "======================================================================="
echo ""
cd /home/jose_fuenzalida/Escritorio/EVA_AplicacionesIA_JOSE_FUENZALIDA
# Activar entorno y ejecutar tensorboard
source venv/bin/activate
tensorboard --logdir=./logs --port=6006
