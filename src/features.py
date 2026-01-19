#!/usr/bin/env python3
"""
Feature Extraction Module for DNA Sequence Classification

This module provides functions to extract features from DNA sequences:
- K-mer frequency features
- GC content
- Conversion to Pandas DataFrame for ML
"""

from collections import defaultdict
from typing import Dict, List, Optional
import pandas as pd


def get_kmers(sequence: str, k: int = 6) -> Dict[str, float]:
    """
    Calculate frequency of all overlapping k-mers in a DNA sequence.
    
    Args:
        sequence: DNA sequence string (A, T, G, C)
        k: Length of k-mers (default: 6)
    
    Returns:
        Dictionary mapping k-mer strings to their frequency (count / total k-mers)
    
    Example:
        >>> get_kmers("ATGATG", k=3)
        {'ATG': 0.5, 'TGA': 0.25, 'GAT': 0.25}
    """
    sequence = sequence.upper().strip()
    
    if len(sequence) < k:
        return {}
    
    # Count k-mers
    kmer_counts = defaultdict(int)
    total_kmers = len(sequence) - k + 1
    
    for i in range(total_kmers):
        kmer = sequence[i:i+k]
        # Only count valid DNA k-mers
        if all(base in 'ATGC' for base in kmer):
            kmer_counts[kmer] += 1
    
    # Convert counts to frequencies
    kmer_freq = {kmer: count / total_kmers for kmer, count in kmer_counts.items()}
    
    return kmer_freq


def calculate_gc_content(sequence: str) -> float:
    """
    Calculate GC content of a DNA sequence.
    
    Args:
        sequence: DNA sequence string
    
    Returns:
        GC content as a fraction (0.0 to 1.0)
    
    Example:
        >>> calculate_gc_content("ATGC")
        0.5
    """
    sequence = sequence.upper().strip()
    
    if len(sequence) == 0:
        return 0.0
    
    gc_count = sequence.count('G') + sequence.count('C')
    return gc_count / len(sequence)


def get_all_possible_kmers(k: int = 6) -> List[str]:
    """
    Generate all possible k-mers of length k for DNA (A, T, G, C).
    
    Args:
        k: Length of k-mers
    
    Returns:
        List of all possible k-mer strings
    """
    from itertools import product
    
    bases = ['A', 'T', 'G', 'C']
    return [''.join(kmer) for kmer in product(bases, repeat=k)]


def sequences_to_dataframe(
    sequences: List[str],
    labels: Optional[List[int]] = None,
    k: int = 6,
    include_gc: bool = True
) -> pd.DataFrame:
    """
    Convert a list of DNA sequences into a feature DataFrame.
    
    Args:
        sequences: List of DNA sequence strings
        labels: Optional list of labels (0/1) for classification
        k: K-mer length for feature extraction
        include_gc: Whether to include GC content as a feature
    
    Returns:
        DataFrame with k-mer frequencies as columns and optional GC content
    
    Example:
        >>> df = sequences_to_dataframe(["ATGATGATG", "GCGCGCGCG"], labels=[1, 0])
    """
    # Generate all possible k-mers for consistent columns
    all_kmers = get_all_possible_kmers(k)
    
    # Initialize feature matrix
    feature_data = []
    
    for seq in sequences:
        # Get k-mer frequencies for this sequence
        kmer_freq = get_kmers(seq, k)
        
        # Create row with all possible k-mers (0 if not present)
        row = {kmer: kmer_freq.get(kmer, 0.0) for kmer in all_kmers}
        
        # Add GC content if requested
        if include_gc:
            row['gc_content'] = calculate_gc_content(seq)
        
        feature_data.append(row)
    
    # Create DataFrame
    df = pd.DataFrame(feature_data)
    
    # Add labels if provided
    if labels is not None:
        df['label'] = labels
    
    return df


def load_fasta(filepath: str) -> List[str]:
    """
    Load sequences from a FASTA file.
    
    Args:
        filepath: Path to FASTA file
    
    Returns:
        List of sequences (headers are discarded)
    """
    sequences = []
    current_seq = []
    
    with open(filepath, 'r') as f:
        for line in f:
            line = line.strip()
            if line.startswith('>'):
                # Save previous sequence if exists
                if current_seq:
                    sequences.append(''.join(current_seq))
                    current_seq = []
            else:
                current_seq.append(line)
        
        # Don't forget the last sequence
        if current_seq:
            sequences.append(''.join(current_seq))
    
    return sequences


# Demo/test code
if __name__ == "__main__":
    from pathlib import Path
    
    print("=" * 60)
    print("DNA Feature Extraction Module Demo")
    print("=" * 60)
    
    # Test with sample sequence
    test_seq = "ATGATGATGCGCGCGC"
    print(f"\nTest sequence: {test_seq}")
    print(f"Length: {len(test_seq)} bp")
    print(f"GC content: {calculate_gc_content(test_seq):.2%}")
    
    # Show k-mer frequencies (k=3 for demo)
    kmers = get_kmers(test_seq, k=3)
    print(f"\n3-mer frequencies:")
    for kmer, freq in sorted(kmers.items(), key=lambda x: -x[1])[:5]:
        print(f"  {kmer}: {freq:.3f}")
    
    # Load actual data if available
    data_dir = Path(__file__).parent.parent / "data"
    promoter_file = data_dir / "promoters.fasta"
    non_promoter_file = data_dir / "non_promoters.fasta"
    
    if promoter_file.exists() and non_promoter_file.exists():
        print(f"\n{'=' * 60}")
        print("Loading training data...")
        
        promoters = load_fasta(promoter_file)
        non_promoters = load_fasta(non_promoter_file)
        
        print(f"  Loaded {len(promoters)} promoter sequences")
        print(f"  Loaded {len(non_promoters)} non-promoter sequences")
        
        # Create feature DataFrame
        all_sequences = promoters + non_promoters
        labels = [1] * len(promoters) + [0] * len(non_promoters)
        
        print("\nExtracting features (k=6)...")
        df = sequences_to_dataframe(all_sequences, labels, k=6)
        
        print(f"\nFeature matrix shape: {df.shape}")
        print(f"  - Samples: {df.shape[0]}")
        print(f"  - Features: {df.shape[1] - 1} (including GC content)")
        
        # Save feature matrix
        output_file = data_dir / "features.csv"
        df.to_csv(output_file, index=False)
        print(f"\n✅ Features saved to: {output_file}")
        
        # Show class distribution
        print(f"\nClass distribution:")
        print(f"  Promoters (1): {df['label'].sum()}")
        print(f"  Non-promoters (0): {len(df) - df['label'].sum()}")
    else:
        print("\n⚠️  Training data not found. Run generate_dummy_data.py first.")
