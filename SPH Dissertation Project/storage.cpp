        if(n % 50 == 0)
        {
            double grad_f_x = 0;
            double grad_f_y = 0;

            double x_i = Particles[2025].position[0];
            double y_i = Particles[2025].position[1];

            // Compute gradient of linear function for testing.
            for(int j = 0; j < Particles[2025].QueryIDs.size(); j++)
            {
                int Neighbour_idx = Particles[2025].QueryIDs[j];

                double x_j = Particles[Neighbour_idx].position[0];
                double y_j = Particles[Neighbour_idx].position[1];

                double x_diff = x_i - x_j;
                double y_diff = y_i - y_j;

                // Apply the minimum image convention to x component differences.
                if (x_diff > 0.5 * L)
                {
                    x_diff -= L;
                }
                else if (x_diff < -0.5 * L)
                {
                    x_diff += L;
                } 

                // Compute inter-particle distance squared.
                double dist_sq = x_diff * x_diff + y_diff * y_diff;

                // Skip computation if the particle is outside the support radius.
                if(dist_sq > 4 * Particles[2025].h * Particles[2025].h) continue;

                // Initialise, compute, and renormalise the kernel gradient for each particle.
                double gradW[2] = {0, 0};
                GradW(x_diff, y_diff, dist_sq, Particles[2025].h, gradW);
                Normalise_Grad(Particles[2025].L, gradW);

                // Compute neighbour volume.
                double volume = Particles[Neighbour_idx].mass / Particles[Neighbour_idx].density;

                grad_f_x += (2 * x_j * x_j + 2 * y_j * y_j - (2 * x_i * x_i + 2 * y_i * y_i)) * gradW[0] * volume;
                grad_f_y += (2 * x_j * x_j + 2 * y_j * y_j - (2 * x_i * x_i + 2 * y_i * y_i)) * gradW[1] * volume;
            }

            std::cout << "X component: " << std::setprecision(16) <<  fabs(grad_f_x - (4 * x_i)) << ". Y component: " << std::setprecision(16) <<  fabs(grad_f_y - (4 * y_i)) << "." << "\n";
        }