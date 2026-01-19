#!/usr/bin/env python3
"""
Promoter Sequence Predictor
===========================

Predict whether a DNA sequence is a promoter (1) or non-promoter (0)
using the trained SVM classifier.

Usage:
    python predict.py SEQUENCE
    python predict.py --file sequences.fasta
    echo "ATGATGATG..." | python predict.py --stdin
"""

import argparse
import sys
from pathlib import Path

# Add src to path
script_dir = Path(__file__).parent
sys.path.insert(0, str(script_dir / 'src'))

import joblib
import numpy as np
from features import get_kmers, calculate_gc_content, get_all_possible_kmers


def load_model(model_path: Path = None):
    """Load the trained model from disk."""
    if model_path is None:
        model_path = script_dir / 'models' / 'promoter_predictor.pkl'
    
    if not model_path.exists():
        print(f"❌ Error: Model not found at {model_path}")
        print("   Run notebooks/model_training.py first to train the model.")
        sys.exit(1)
    
    return joblib.load(model_path)


def sequence_to_features(sequence: str, k: int = 6) -> np.ndarray:
    """
    Convert a single DNA sequence to feature vector.
    
    Args:
        sequence: DNA sequence string
        k: k-mer length (must match training)
    
    Returns:
        Feature vector as numpy array
    """
    sequence = sequence.upper().strip()
    
    # Validate sequence
    valid_bases = set('ATGC')
    invalid_bases = set(sequence) - valid_bases
    if invalid_bases:
        print(f"⚠️  Warning: Invalid bases found: {invalid_bases}")
        print("   Only A, T, G, C are valid. Proceeding anyway...")
    
    # Get k-mer frequencies
    kmer_freq = get_kmers(sequence, k)
    
    # Get all possible k-mers (same order as training)
    all_kmers = get_all_possible_kmers(k)
    
    # Create feature vector with same order as training
    features = [kmer_freq.get(kmer, 0.0) for kmer in all_kmers]
    
    # Add GC content
    gc_content = calculate_gc_content(sequence)
    features.append(gc_content)
    
    return np.array(features).reshape(1, -1)


def predict_sequence(model, sequence: str) -> dict:
    """
    Make prediction for a single sequence.
    
    Returns:
        Dictionary with prediction results
    """
    # Extract features
    features = sequence_to_features(sequence)
    
    # Get prediction and probability
    prediction = model.predict(features)[0]
    probabilities = model.predict_proba(features)[0]
    
    return {
        'sequence_length': len(sequence),
        'gc_content': calculate_gc_content(sequence),
        'prediction': int(prediction),
        'label': 'PROMOTER' if prediction == 1 else 'NON-PROMOTER',
        'probability_non_promoter': probabilities[0],
        'probability_promoter': probabilities[1],
        'confidence': max(probabilities)
    }


def load_fasta_sequences(filepath: str) -> list:
    """Load sequences from a FASTA file."""
    sequences = []
    current_seq = []
    current_header = None
    
    with open(filepath, 'r') as f:
        for line in f:
            line = line.strip()
            if line.startswith('>'):
                if current_seq:
                    sequences.append((current_header, ''.join(current_seq)))
                current_header = line[1:]
                current_seq = []
            else:
                current_seq.append(line)
        
        if current_seq:
            sequences.append((current_header, ''.join(current_seq)))
    
    return sequences


def main():
    parser = argparse.ArgumentParser(
        description='Predict if DNA sequence is a promoter or non-promoter',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python predict.py ATGATGATGCGCGCGC
  python predict.py --file test_sequences.fasta
  echo "ATGATGATGCGCGCGC" | python predict.py --stdin
        """
    )
    
    parser.add_argument(
        'sequence',
        nargs='?',
        help='DNA sequence to classify'
    )
    parser.add_argument(
        '--file', '-f',
        help='Path to FASTA file with sequences to classify'
    )
    parser.add_argument(
        '--stdin',
        action='store_true',
        help='Read sequence from stdin'
    )
    parser.add_argument(
        '--model', '-m',
        help='Path to trained model file (default: models/promoter_predictor.pkl)'
    )
    
    args = parser.parse_args()
    
    # Load model
    model_path = Path(args.model) if args.model else None
    print("Loading model...")
    model = load_model(model_path)
    print("✅ Model loaded successfully\n")
    
    sequences_to_predict = []
    
    # Determine input source
    if args.file:
        # Load from FASTA file
        sequences_to_predict = load_fasta_sequences(args.file)
        print(f"Loaded {len(sequences_to_predict)} sequences from {args.file}\n")
    
    elif args.stdin:
        # Read from stdin
        sequence = sys.stdin.read().strip()
        # Remove any FASTA header if present
        if sequence.startswith('>'):
            lines = sequence.split('\n')
            sequence = ''.join(lines[1:])
        sequences_to_predict = [('stdin', sequence)]
    
    elif args.sequence:
        # Use command line argument
        sequences_to_predict = [('input', args.sequence)]
    
    else:
        parser.print_help()
        print("\n❌ Error: Please provide a sequence, --file, or --stdin")
        sys.exit(1)
    
    # Make predictions
    print("=" * 60)
    print("PREDICTION RESULTS")
    print("=" * 60)
    
    for name, sequence in sequences_to_predict:
        result = predict_sequence(model, sequence)
        
        print(f"\n📍 Sequence: {name}")
        print(f"   Length: {result['sequence_length']} bp")
        print(f"   GC Content: {result['gc_content']:.1%}")
        print()
        print(f"   🎯 Prediction: {result['label']}")
        print(f"   📊 Probability (Promoter): {result['probability_promoter']:.4f}")
        print(f"   📊 Probability (Non-Promoter): {result['probability_non_promoter']:.4f}")
        print(f"   💪 Confidence: {result['confidence']:.1%}")
    
    print("\n" + "=" * 60)


if __name__ == "__main__":
    main()
