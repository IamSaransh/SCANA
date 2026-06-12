"""
SCANA: Scene-Context-Aware Normality Adaptation for Temporally-Grounded Video Anomaly Detection

Training-free · All models frozen · No domain-specific data required
Built on top of LAVAD (CVPR 2024) with four novel modules:
    M1: Scene Context Encoder
    M2: Normality Definition Generator
    M3: Context-Conditioned Scoring (integrated into LAVAD scripts)
    M4: Temporal Boundary Refinement
"""

__version__ = "0.1.0"
