# Gerekli kütüphaneleri içeri aktar
from transformers import pipeline

# Zero-shot sınıflandırıcı pipeline'ı oluştur
# Model belirtilmediği için, varsayılan olarak facebook/bart-large-mnli modelini kullanacaktır.
classifier = pipeline("zero-shot-classification")

print("Sınıflandırıcı başarıyla yüklendi (Varsayılan model kullanıldı).")

# Örnek e-postalar
email1 = (
"""
I would like to schedule a meeting this week to discuss the latest updates on
the project and review any challenges we may be facing.
Please let me know your availability, and I'll send a calendar invite accordingly.
"""
)

email2 = (
"""
We are writing to inform you of recent changes to the terms of your account.
Please log in to your online banking to review the update and ensure all your details are up to date.
"""
)

email3 = (
"""
I hope you're doing well! I just wanted to check in and see how things are
going with you, it's been a while since we last chatted.
Let me know if you'd like to catch up over a call soon.
"""
)

# Sınıflandırma etiketleri (model eğitimde bunları görmedi)
labels = ["work", "bank", "family", "shopping"]

def email_classifier(email):
    # E-postayı ve etiketleri pipeline'a gönder
    result = classifier(email, labels)

    print("-" * 30)
    print(f"E-posta: \n{email.strip()}")
    
    # Sınıflandırılmış etiketleri ve skorlarını yazdır
    print(f"Etiketler: \n{result['labels']}")
    print(f"Skorlar: \n{result['scores']}")
    print("-" * 30)
    
# Her bir e-postayı test et
print("\n--- E-POSTA 1 SINIFLANDIRILIYOR (İŞ) ---")
email_classifier(email1) 

print("\n--- E-POSTA 2 SINIFLANDIRILIYOR (BANKA) ---")
email_classifier(email2)

print("\n--- E-POSTA 3 SINIFLANDIRILIYOR (AİLE) ---")
email_classifier(email3)