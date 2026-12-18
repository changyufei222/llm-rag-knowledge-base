# LLM RAG Knowledge Base Interface Guide

[English](./INTERFACE_GUIDE_EN.md) | [中文](./INTERFACE_GUIDE_CN.md)

## Purpose

Knowledge-base, ingest, retrieval, and quality-gate layer.

## Intended Readers

Reviewers checking RAG engineering, provenance, retrieval design, and offline evaluation.

## How To Read This Repository

- Start from README.md and FINAL_RESULT_SUMMARY.md.
- src/ragkb/ contains the service, retrieval, ingest, reasoning, and evaluation code.
- data/sample/ and data/hf_*_sample/ are public demo data.
- reports/ contains formal report snapshots, not raw private data.

## Repository Boundary

This repository is an upload-ready public package. Local paths, runtime caches, logs, private raw data, model weights, and temporary working files were excluded before upload.

## Language Switch

Use the links at the top of this file to switch between the English and Chinese interface guides.