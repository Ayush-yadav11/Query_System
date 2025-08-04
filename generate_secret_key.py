#!/usr/bin/env python3
"""
Script to generate a secure secret key for the application
"""

import secrets
import string

def generate_secret_key(length=32):
    """Generate a secure random secret key"""
    return secrets.token_urlsafe(length)

def generate_hackrx_token():
    """Generate a secure HACKRX token"""
    return secrets.token_hex(32)

if __name__ == "__main__":
    print("=== Secret Key Generator ===")
    print()
    print("SECRET_KEY (for JWT signing):")
    print(generate_secret_key())
    print()
    print("HACKRX_TOKEN (for API authentication):")
    print(generate_hackrx_token())
    print()
    print("Copy these values to your .env file")