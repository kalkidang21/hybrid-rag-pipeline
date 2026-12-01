# New Hire Engineering Onboarding Guide

**Document ID:** GUIDE-ENG-01  
**Last Updated:** October 2026  
**Owner:** Engineering Enablement

## 1. Hardware & Security Setup (Day 1–3)
- Engineers receive either a MacBook Pro (M4 Pro, 36GB RAM) or a ThinkPad running Ubuntu/Windows WSL2.
- All company laptops enforce full-disk encryption and 1Password for credential management.
- To access staging or production dashboards, install **WireGuard** and import the `novagrid-prod` VPN profile from Okta.
- Complete the mandatory **Security & Data Privacy Awareness Training** in Workday within your first **14 calendar days**.

## 2. Key Slack Channels
- `#ask-it` — Laptop issues, software licenses, Okta access requests.
- `#eng-help` — Architecture questions, local dev setup troubleshooting.
- `#incidents` — Live production alerts and SEV-2 coordination.
- `#announcements` — Company-wide updates (read-only).

## 3. Onboarding Buddy & First PR
Every new engineer is paired with an **Onboarding Buddy** for their first **30 days**. Your goal in Week 1 is to ship one small, low-risk pull request (such as fixing a typo in documentation or adding a unit test) to verify your Git, CI/CD, and code review workflow works end to end.
