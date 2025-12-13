#!/bin/bash
# Script para activar el entorno virtual del proyecto

echo "==========================================="
echo "ACTIVANDO ENTORNO VIRTUAL"
echo "==========================================="
echo ""

# Activar entorno virtual
source venv/bin/activate

echo "✓ Entorno virtual activado"
echo ""
echo "Python version:"
python --version
echo ""
echo "Ubicación de Python:"
which python
echo ""
echo "==========================================="
echo "ENTORNO LISTO PARA USAR"
echo "==========================================="
echo ""
echo "Comandos disponibles:"
echo "  1. Script interactivo:  python ejecutar_proyecto.py  (RECOMENDADO)"
echo "  2. Entrenar modelos:    python train_parking.py"
echo "  3. Evaluar modelos:     python evaluate_policy.py"
echo "  4. Ver logs:            tensorboard --logdir=./logs"
echo "  5. Desactivar:          deactivate"
echo ""

