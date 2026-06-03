from manim import *

class SystemArchitecture(Scene):
    def construct(self):
        # Helper to render text at high resolution and scale down to avoid Pango kerning/spacing bugs
        def make_text(string, size, color=WHITE):
            render_size = 48
            return Text(string, font_size=render_size, color=color).scale(size / render_size)

        # Title of the animation
        title = make_text("hardware-eval System Architecture", 32, color=BLUE).to_edge(UP)
        self.play(Write(title))
        self.wait(0.5)

        # 1. Define Profiler Block (Left)
        profiler_box = RoundedRectangle(width=3.2, height=1.6, color=TEAL, corner_radius=0.2)
        profiler_title = make_text("Profiler", 18, color=TEAL)
        profiler_desc = VGroup(
            make_text("OS, CPU, Core Counts,", 11, color=GRAY),
            make_text("Live RAM Bandwidth", 11, color=GRAY)
        ).arrange(DOWN, buff=0.14)
        
        profiler_text = VGroup(profiler_title, profiler_desc).arrange(DOWN, buff=0.22)
        profiler_text.move_to(profiler_box.get_center())
        profiler_grp = VGroup(profiler_box, profiler_text).shift(4.5 * LEFT + 0.8 * UP)

        # 2. Define Model Registry Block (Bottom-Left)
        registry_box = RoundedRectangle(width=3.2, height=1.6, color=GOLD, corner_radius=0.2)
        registry_title = make_text("Model Registry", 18, color=GOLD)
        registry_desc = VGroup(
            make_text("Params, Layer Count,", 11, color=GRAY),
            make_text("GQA Ratio, SSMs, MoE", 11, color=GRAY)
        ).arrange(DOWN, buff=0.14)
        
        registry_text = VGroup(registry_title, registry_desc).arrange(DOWN, buff=0.22)
        registry_text.move_to(registry_box.get_center())
        registry_grp = VGroup(registry_box, registry_text).shift(4.5 * LEFT + 1.8 * DOWN)

        # Animate left inputs entering
        self.play(
            Create(profiler_box), Write(profiler_text),
            Create(registry_box), Write(registry_text),
            run_time=1.5
        )
        self.wait(0.5)

        # 3. Define Simulator Engine (Center)
        sim_box = RoundedRectangle(width=3.8, height=2.2, color=BLUE, corner_radius=0.25)
        sim_title = make_text("Simulator Engine", 20, color=BLUE)
        sim_desc = VGroup(
            make_text("Calculates Weight/KV Sizes", 11, color=GRAY),
            make_text("Estimates GFLOPS Capability", 11, color=GRAY),
            make_text("Applies Roofline Model", 11, color=GRAY)
        ).arrange(DOWN, buff=0.14)
        
        sim_text = VGroup(sim_title, sim_desc).arrange(DOWN, buff=0.22)
        sim_text.move_to(sim_box.get_center())
        sim_grp = VGroup(sim_box, sim_text).shift(0.5 * DOWN)

        # Draw Arrows from Inputs to Simulator (using updated vertical offsets)
        arrow_top = Arrow(profiler_grp.get_right(), sim_grp.get_left() + 0.6 * UP, color=TEAL, buff=0.1)
        arrow_bottom = Arrow(registry_grp.get_right(), sim_grp.get_left() + 0.6 * DOWN, color=GOLD, buff=0.1)

        self.play(
            GrowArrow(arrow_top),
            GrowArrow(arrow_bottom),
            Create(sim_box),
            Write(sim_text),
            run_time=1.5
        )
        self.wait(0.5)

        # 4. Define CLI / Output Block (Right)
        cli_box = RoundedRectangle(width=3.2, height=1.8, color=GREEN, corner_radius=0.2)
        cli_title = make_text("CLI Output / Report", 18, color=GREEN)
        cli_desc = VGroup(
            make_text("Detailed Projections", 11, color=GRAY),
            make_text("Interactive Simulations", 11, color=GRAY),
            make_text("ASCII Roofline Plots", 11, color=GRAY)
        ).arrange(DOWN, buff=0.14)
        
        cli_text = VGroup(cli_title, cli_desc).arrange(DOWN, buff=0.22)
        cli_text.move_to(cli_box.get_center())
        cli_grp = VGroup(cli_box, cli_text).shift(4.5 * RIGHT + 0.5 * DOWN)

        arrow_out = Arrow(sim_grp.get_right(), cli_grp.get_left(), color=GREEN, buff=0.1)

        self.play(
            GrowArrow(arrow_out),
            Create(cli_box),
            Write(cli_text),
            run_time=1.5
        )
        self.wait(1.0)

        # Highlight data flow animation
        glow_circle1 = Circle(radius=0.1, color=YELLOW, fill_opacity=0.8).move_to(profiler_grp.get_right())
        glow_circle2 = Circle(radius=0.1, color=YELLOW, fill_opacity=0.8).move_to(registry_grp.get_right())

        self.play(
            glow_circle1.animate.move_to(sim_grp.get_left() + 0.6 * UP),
            glow_circle2.animate.move_to(sim_grp.get_left() + 0.6 * DOWN),
            run_time=1.5
        )
        self.play(FadeOut(glow_circle1), FadeOut(glow_circle2))

        glow_circle3 = Circle(radius=0.1, color=YELLOW, fill_opacity=0.8).move_to(sim_grp.get_right())
        self.play(
            glow_circle3.animate.move_to(cli_grp.get_left()),
            run_time=1.5
        )
        self.play(FadeOut(glow_circle3))
        self.wait(2.0)

        # Cleanup scene
        self.play(
            FadeOut(title),
            FadeOut(profiler_grp),
            FadeOut(registry_grp),
            FadeOut(sim_grp),
            FadeOut(cli_grp),
            FadeOut(arrow_top),
            FadeOut(arrow_bottom),
            FadeOut(arrow_out)
        )
        self.wait(0.5)
