#!usr/bin/perl -w
############################################################################
#The package requires the direction of a file. The normalized PSSM and WOP are  
#extraced and returned by the package. The chain and its length are also returned.
############################################################################

package read_PSSM;
BEGIN{}

#####The body of the package
sub read_PSSM
{
	my($dir_in)=@_;
	my @PSSM=();
	my @WOP=();
	my $chain_len=0;
	my @chain=();
	
	open(IN,$dir_in)||die "Can not open file: $dir_in in the read_PSSM package\n";
	my $raw;
	my @raw_pssm=();
	my @raw_wop=();
	while($raw=<IN>)
	{
		@raw_pssm=();
		@raw_wop=();
		$raw=~s/\n|\r//g;
		my @raw_inf=split(/ +/,$raw);
		my $num=scalar(@raw_inf);
		my $t=0;
		my $sum=0;
		if($num>42)
		{
			$chain[$chain_len]=$raw_inf[2];
			$chain_len++;
			for(my $i=0; $i<20;$i++)
			{
				$raw_pssm[$t]=1/(1+exp(-$raw_inf[$i+3]));
				$raw_wop[$t]=$raw_inf[$i+23];
				$t++;
			}
			
			for($i=0;$i<20;$i++)
			{
				$sum+=$raw_wop[$i];
			}
			for($i=0;$i<20;$i++)
			{
				if($sum==0)
				{
					$raw_wop[$i]=0;
				}
				else
				{
					$raw_wop[$i]=$raw_wop[$i]/$sum;
				}			
			}
			push @PSSM,[@raw_pssm];
			push @WOP,[@raw_wop];
		}
	}
	close(IN);
	return(\@PSSM,\@WOP,\@chain,$chain_len);     ###有数组和hash返回时必须如此，perl返回值是平铺的，返回值的接受用标量$mssm_matrixm，然后@PSSM=@$pssm_matrix
}
#####################################
return 1;
END{}