
"use strict";

const canvas = document.getElementById("network-background");

if (canvas) {
    const context = canvas.getContext("2d");

    const reducedMotion = window.matchMedia(
        "(prefers-reduced-motion: reduce)"
    );

    let width;
    let height;
    let particles = [];

    function resize() {
        width = canvas.width = window.innerWidth;
        height = canvas.height = window.innerHeight;

        const count = Math.min(
            65,
            Math.max(
                20,
                Math.floor(width * height / 22000)
            )
        );

        particles = Array.from(
            { length: count },
            () => ({
                x: Math.random() * width,
                y: Math.random() * height,
                vx: (Math.random() - 0.5) * 0.35,
                vy: (Math.random() - 0.5) * 0.35,
                radius: 1 + Math.random() * 1.8
            })
        );
    }

    function draw() {
        context.clearRect(0, 0, width, height);

        particles.forEach(point => {
            if (!reducedMotion.matches) {
                point.x += point.vx;
                point.y += point.vy;

                if (point.x < 0 || point.x > width) {
                    point.vx *= -1;
                    point.x = Math.max(
                        0, Math.min(width, point.x)
                    );
                }

                if (point.y < 0 || point.y > height) {
                    point.vy *= -1;
                    point.y = Math.max(
                        0, Math.min(height, point.y)
                    );
                }
            }

            context.beginPath();

            context.arc(
                point.x,
                point.y,
                point.radius,
                0,
                Math.PI * 2
            );

            context.fillStyle = "rgba(34,211,238,0.45)";
            context.fill();
        });

        for (let i = 0; i < particles.length; i++) {
            for (
                let j = i + 1;
                j < particles.length;
                j++
            ) {
                const a = particles[i];
                const b = particles[j];

                const distance = Math.hypot(
                    a.x - b.x,
                    a.y - b.y
                );

                if (distance < 135) {
                    const opacity =
                        (1 - distance / 135) * 0.18;

                    context.beginPath();
                    context.moveTo(a.x, a.y);
                    context.lineTo(b.x, b.y);

                    context.strokeStyle =
                        `rgba(34,211,238,${opacity})`;

                    context.stroke();
                }
            }
        }
    }

    function animate() {
        if (!document.hidden) {
            draw();
        }

        requestAnimationFrame(animate);
    }

    window.addEventListener("resize", resize);

    resize();
    animate();
}
