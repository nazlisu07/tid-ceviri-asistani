"""TİD Çeviri Asistanı — komut satırı girişi.

    python main.py isaret            # İşaret → Türkçe (web kamerası, gerçek zamanlı)
    python main.py metin "Merhaba, okula gidiyorum"   # Türkçe → İşaret (iskelet animasyonu)
    python main.py metin             # etkileşimli mod
"""

import argparse


def main() -> None:
    p = argparse.ArgumentParser(description="Türk İşaret Dili ⇄ Türkçe çeviri asistanı")
    sub = p.add_subparsers(dest="mode", required=True)

    s = sub.add_parser("isaret", help="İşaret → Türkçe (kamera)")
    s.add_argument("--camera", type=int, default=0)
    s.add_argument("--threshold", type=float, default=0.8)

    t = sub.add_parser("metin", help="Türkçe → İşaret")
    t.add_argument("text", nargs="*")
    t.add_argument("--fps", type=int, default=30)

    args = p.parse_args()
    if args.mode == "isaret":
        from src.sign_to_text import run
        run(args.camera, args.threshold)
    else:
        from src.text_to_sign import play
        if args.text:
            play(" ".join(args.text), args.fps)
        else:
            while (line := input("Metin (çıkış için boş): ").strip()):
                play(line, args.fps)


if __name__ == "__main__":
    main()
