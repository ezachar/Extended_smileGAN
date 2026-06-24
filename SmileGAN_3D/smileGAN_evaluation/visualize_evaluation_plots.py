import os
from SmileGAN_3D.visualization_functions import plot_convergence_metrics_thesis_separate, plot_training_losses_thesis_separate


def visualize_plots(use_Encoder:bool):
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))


    if use_Encoder:
        smile_withEncoder_folder = os.path.join(project_root, "smileGAN_withEncoder")

        convergence_logs_1 = os.path.join(smile_withEncoder_folder, "smile1", "convergence_logs_withoutflag_fold0", "convergence_logs.csv")
        convergence_logs_2 = os.path.join(smile_withEncoder_folder, "smile2", "convergence_logs_withoutflag_fold0", "convergence_logs.csv")

        losses_logs_1 = os.path.join(smile_withEncoder_folder, "smile1", "loss_batches", "losses_0_withoutflag0.json")
        losses_logs_2 = os.path.join(smile_withEncoder_folder, "smile2", "loss_batches", "losses_0_withoutflag0.json")


        plot_convergence_metrics_thesis_separate(
            convergence_logs_1,
            convergence_logs_2,
            "joint",
            setting_title="Joint Encoder: UNet1 vs UNet2"
        )

        plot_training_losses_thesis_separate(
            losses_logs_1,
            losses_logs_2,
            "joint",
            setting_title="Joint Encoder Training: UNet1 vs UNet2"
        )

    else:
        smile_withoutEncoder_folder = os.path.join(project_root, "smileGAN_withoutEncoder")


        convergence_logs_1 = os.path.join(smile_withoutEncoder_folder, "smile1", "convergence_logs_withoutflag_fold0", "convergence_logs.csv")
        convergence_logs_2 = os.path.join(smile_withoutEncoder_folder, "smile2", "convergence_logs_withoutflag_fold0", "convergence_logs.csv")

        losses_logs_1 = os.path.join(smile_withoutEncoder_folder, "smile1", "loss_batches", "losses_0_withoutflag0.json")
        losses_logs_2 = os.path.join(smile_withoutEncoder_folder, "smile2", "loss_batches", "losses_0_withoutflag0.json")


        plot_convergence_metrics_thesis_separate(
            convergence_logs_1,
            convergence_logs_2,
            "frozen",
            setting_title="Frozen Encoder: UNet1 vs UNet2"
        )

        plot_training_losses_thesis_separate(
            losses_logs_1,
            losses_logs_2,
            "frozen",
            setting_title="Frozen Encoder Training: UNet1 vs UNet2"
        )


visualize_plots(use_Encoder=True)