import matplotlib.pyplot as plt

fig, axs = plt.subplots(2, 2, figsize=(12, 10))

img1 = plt.imread("engagement_by_content.png")
img2 = plt.imread("engagement_by_difficulty.png")
img3 = plt.imread("brainwaves_by_engagement.png")
img4 = plt.imread("feature_importance.png")

axs[0, 0].imshow(img1)
axs[0, 0].axis("off")
axs[0, 0].set_title("Engagement by Content Type")

axs[0, 1].imshow(img2)
axs[0, 1].axis("off")
axs[0, 1].set_title("Engagement by Difficulty")

axs[1, 0].imshow(img3)
axs[1, 0].axis("off")
axs[1, 0].set_title("Brainwave Power by Engagement")

axs[1, 1].imshow(img4)
axs[1, 1].axis("off")
axs[1, 1].set_title("Feature Importance")

plt.suptitle("Predicting Student Engagement from EEG Signals — Results Dashboard", fontsize=16)
plt.tight_layout()
plt.savefig("final_dashboard.png", dpi=150)
plt.show()

